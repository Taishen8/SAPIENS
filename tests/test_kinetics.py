"""Unit tests for frozen `exp_softL1` kinetics and spectroscopy summaries."""

from __future__ import annotations

import numpy as np
import pytest

from sapiens.exp_analysis import (
    EXTINCTION_PATH_261208,
    PEPTIDE_CONC_UM,
    fit_exp_soft_l1,
    fit_michaelis_menten,
    fit_sample_pnpa_dataset,
    summarize_spectroscopy,
)


def test_fit_exp_soft_l1_recovers_initial_rate_with_outlier() -> None:
    t = np.linspace(0.0, 600.0, 25)
    v0_true = 0.08
    tau_true = 400.0
    y = 0.5 + v0_true * tau_true * (-np.expm1(-t / tau_true))
    y[10] += 8.0  # Single large spike outlier

    res = fit_exp_soft_l1(t, y)
    assert res.success
    assert abs(res.rate_uM_s - v0_true) / v0_true < 0.05


def test_fit_exp_soft_l1_guards_short_and_nonfinite() -> None:
    with pytest.raises(ValueError):
        fit_exp_soft_l1([0, 1, 2], [0.0, 0.1, 0.2])
    with pytest.raises(ValueError):
        fit_exp_soft_l1([0, 1, 2, 3, 4, 5], [0.0, np.nan, 0.2, 0.3, 0.4, 0.5])


def test_fit_michaelis_menten_recovers_parameters() -> None:
    s = np.array([0.2, 0.5, 1.0, 2.0])
    kcat_true = 0.05
    km_true = 0.8
    v = (kcat_true * PEPTIDE_CONC_UM) * s / (s + km_true)

    res = fit_michaelis_menten(s, v, peptide_conc_uM=PEPTIDE_CONC_UM)
    assert not res.numerical_limit
    assert abs(res.kcat_s_1 - kcat_true) < 1e-4
    assert abs(res.km_mM - km_true) < 1e-3
    assert res.mm_r2 > 0.9999

    with pytest.raises(ValueError):
        fit_michaelis_menten(s, v, peptide_conc_uM=0.0)
    with pytest.raises(ValueError):
        fit_michaelis_menten([0.0, 0.0], [0.0, 0.1], peptide_conc_uM=PEPTIDE_CONC_UM)


def test_sample_pnpa_traces_and_spectroscopy() -> None:
    kin = fit_sample_pnpa_dataset(extinction_path=EXTINCTION_PATH_261208)
    assert len(kin) == 2
    assert all(row["accepted"] for row in kin)
    assert {row["sample"] for row in kin} == {"F6", "IIQ"}

    spec = summarize_spectroscopy()
    assert spec["cd_estimable_n"] == 108
    assert spec["cd_depth_spearman_rho"] > 0.5
    assert spec["ftir_blue_shifted"] == 10
    assert spec["ftir_n"] == 10
    assert spec["ftir_sign_test_sidedness"] == "two-sided"
    assert abs(spec["ftir_sign_p"] - 0.001953125) < 1e-6
    assert abs(spec["ftir_fwhm_median_minus_zn_cm1"] - 26.40) < 0.1
    assert abs(spec["ftir_fwhm_median_plus_zn_cm1"] - 18.32) < 0.1
    assert abs(spec["ftir_fwhm_wilcoxon_p"] - 0.0059) < 0.001
    assert abs(spec["xrd_4p7_spearman_rho"] - 0.71) < 0.05
