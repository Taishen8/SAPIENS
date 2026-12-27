#!/usr/bin/env python3
"""Single-command end-to-end smoke test for SAPIENS v2 (< 60 s on CPU/MPS).

Verifies all four pipeline stages offline with zero API keys:
  1. Stage 1 (Data Engine): 100-paper vote-9 benchmark + 12/12 clusters + Spy-PU audit.
  2. Stage 2 (Model Engine): Frozen Ridge probe, 5-fold LORO metrics (both train-fold
     and held-out pooled, stepwise AP, prevalence 31/66 = 0.470), sequence scoring
     (N20/F6/IIQ), and a fast 1-epoch CPU/MPS training sanity check.
  3. Stage 3 (Agent & Rules): Offline schema validation & aggregation of cached pass1/pass2
     agent outputs + Rule 1 (Group O) & Rule 2 (fixed P7=I, H=1) statistics.
  4. Stage 4 (Exp. Analysis): Frozen `exp_softL1` fit on bundled raw pNPA progress curves
     (261208 calibration, 8,145.1 M^-1) + curated CD/ATR-FTIR/XRD summaries.

Usage:
    python smoke_test.py
    python smoke_test.py --device cpu
"""

from __future__ import annotations

import argparse
import sys
import time

from sapiens.agent_engine import replay_cached_agent_outputs, summarize_rule_validation
from sapiens.data_engine import audit_spy_pu_dataset, summarize_benchmark
from sapiens.device import describe_environment, resolve_device
from sapiens.exp_analysis import fit_sample_pnpa_dataset, summarize_spectroscopy
from sapiens.model_engine import (
    evaluate_bundled_models,
    quick_training_sanity_check,
    score_sequences,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="SAPIENS v2 end-to-end smoke test.")
    parser.add_argument("--device", default="auto", help="auto, cpu, mps, or cuda")
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = resolve_device(args.device)
    env = describe_environment(device)

    print("=" * 72)
    print("SAPIENS v2.0.1 — End-to-End Smoke Test (All 4 Stages, Offline)")
    print("=" * 72)
    for k, v in env.items():
        print(f"  {k:16s}: {v}")
    print("-" * 72)

    # Stage 1: LLM benchmark + Spy-PU audit
    bench = summarize_benchmark(vote_threshold=9)
    pu = audit_spy_pu_dataset()
    assert bench["clusters_covered"] == 12, f"Expected 12/12 clusters, got {bench['clusters_covered']}"
    got_prec = bench["vote9_bootstrap_yes_only"]["precision"]
    assert abs(got_prec - 0.8931) < 0.01, f"Unexpected vote-9 yes-only precision: {got_prec:.4f}"
    print(
        f"[1/4] Data Engine OK | 100-paper: {bench['clusters_covered']}/{bench['clusters_total']} clusters, "
        f"vote>=9 prec={got_prec:.3f} (yes-only) / "
        f"{bench['vote9_bootstrap_all']['precision']:.3f} (all) | "
        f"Spy-PU n={pu['assembly_total']:,}, fn5% AUPR={pu['stress_fn5_aupr']:.3f}"
    )

    # Stage 2: Frozen probe + 5-fold LORO checkpoints + scoring + 1-epoch train check
    ev = evaluate_bundled_models(device=device)
    canon = ev["loro_models"]["canonical"]
    cat_only = ev["loro_models"]["catalytic_only"]
    probe_c = ev["frozen_probe"]["canonical"]
    assert abs(canon["heldout_pooled_auroc"] - 0.8645) < 0.005, (
        f"Unexpected canonical HO AUROC: {canon['heldout_pooled_auroc']:.4f}"
    )
    assert abs(cat_only["heldout_pooled_auroc"] - 0.6820) < 0.005, (
        f"Unexpected catalysis-only HO AUROC: {cat_only['heldout_pooled_auroc']:.4f}"
    )
    assert abs(probe_c["heldout_auroc"] - 0.8415) < 0.005, (
        f"Unexpected frozen-probe HO AUROC: {probe_c['heldout_auroc']:.4f}"
    )

    sample_seqs = {"N20": "IHVHLYI", "F6": "NHVHFII", "IIQ": "IHIHIQI"}
    preds_by_name = {
        name: row
        for name, row in zip(sample_seqs.keys(), score_sequences(list(sample_seqs.values()), device=device))
    }
    train_chk = quick_training_sanity_check(device=device, n_samples=512)
    assert train_chk["finite"] == 1.0, "1-epoch training sanity check produced non-finite loss"

    print(
        f"[2/4] Model Engine OK | n={ev['n_catalytic']}, prev={ev['class_prevalence']:.3f} "
        f"({ev['n_active']}/{ev['n_catalytic']}), AP=stepwise\n"
        f"      Frozen Ridge Probe  : HO AUROC={probe_c['heldout_auroc']:.3f}, rho={probe_c['heldout_spearman']:+.3f} "
        f"(train AUROC={probe_c['train_fold_auroc_mean']:.3f}+/-{probe_c['train_fold_auroc_sd']:.3f})\n"
        f"      Canonical MTL (LORO): HO AUROC={canon['heldout_pooled_auroc']:.3f}, AP={canon['heldout_pooled_ap_stepwise']:.3f}, "
        f"rho={canon['heldout_pooled_spearman']:+.3f} (train AUROC={canon['train_fold_auroc_mean']:.3f}+/-{canon['train_fold_auroc_sd']:.3f})\n"
        f"      Catalysis-only      : HO AUROC={cat_only['heldout_pooled_auroc']:.3f}, AP={cat_only['heldout_pooled_ap_stepwise']:.3f}, "
        f"rho={cat_only['heldout_pooled_spearman']:+.3f} (train AUROC={cat_only['train_fold_auroc_mean']:.3f}+/-{cat_only['train_fold_auroc_sd']:.3f})\n"
        f"      1-epoch train check : zero_loss={train_chk['zero_loss']:.3f} -> epoch1_loss={train_chk['epoch1_loss']:.3f} (brief warmup)\n"
        f"      Sample scoring      : N20 P(SA)={preds_by_name['N20']['assembly_prob_mean']:.3f}, "
        f"F6 P(SA)={preds_by_name['F6']['assembly_prob_mean']:.3f}, IIQ P(SA)={preds_by_name['IIQ']['assembly_prob_mean']:.3f}"
    )

    # Stage 3: Offline agent replay + Rule 1/2 validation
    rep1 = replay_cached_agent_outputs(pass_number=1)
    rep2 = replay_cached_agent_outputs(pass_number=2)
    rules = summarize_rule_validation()
    assert rep1["all_valid"] and rep2["all_valid"], "Cached agent replay validation failed"
    assert rules["rule1_group_o"]["n_dropped"] == 7, (
        f"Expected 7/7 Group O drops, got {rules['rule1_group_o']['n_dropped']}"
    )
    assert rules["rule2_p7i_matched"]["<640"]["parents_dropped"] == 11, (
        f"Expected 11 Rule 2 <640 parent drops, got {rules['rule2_p7i_matched']['<640']['parents_dropped']}"
    )
    assert rules["rule2_p7i_matched"][">700"]["parents_dropped"] == 10, (
        f"Expected 10 Rule 2 >700 parent drops, got {rules['rule2_p7i_matched']['>700']['parents_dropped']}"
    )
    print(
        f"[3/4] Agent & Rules OK | pass1={rep1['n_runs_validated']} valid, pass2={rep2['n_runs_validated']} valid | "
        f"Rule 1 Group O: {rules['rule1_group_o']['n_dropped']}/{rules['rule1_group_o']['n_pairs']} drop | "
        f"Rule 2 <640: {rules['rule2_p7i_matched']['<640']['parents_dropped']}/{rules['rule2_p7i_matched']['<640']['unique_parents']}, "
        f">700: {rules['rule2_p7i_matched']['>700']['parents_dropped']}/{rules['rule2_p7i_matched']['>700']['unique_parents']}"
    )

    # Stage 4: exp_softL1 kinetics + spectroscopy summary
    kin = fit_sample_pnpa_dataset()
    spec = summarize_spectroscopy()
    assert all(row["accepted"] for row in kin), "One or more sample pNPA fits failed QC"
    assert spec["ftir_blue_shifted"] == 10, f"Expected 10/10 FTIR blue-shifts, got {spec['ftir_blue_shifted']}"
    print(
        f"[4/4] Exp Analysis OK | Single representative curve fits (exp_softL1): "
        + ", ".join(f"{r['sample']}={r['efficiency_M_1_s_1']:.1f} M^-1 s^-1 (R2={r['mm_r2']:.3f})" for r in kin)
        + f"\n      Spectroscopy        : CD depth rho={spec['cd_depth_spearman_rho']:+.3f} (n={spec['cd_estimable_n']}), "
        f"FTIR {spec['ftir_blue_shifted']}/{spec['ftir_n']} blue-shift (two-sided p={spec['ftir_sign_p']:.4f}), "
        f"FWHM {spec['ftir_fwhm_median_minus_zn_cm1']:.1f}->{spec['ftir_fwhm_median_plus_zn_cm1']:.1f} cm^-1 (p={spec['ftir_fwhm_wilcoxon_p']:.4f}), "
        f"XRD 4.7A rho={spec['xrd_4p7_spearman_rho']:+.3f} (n={spec['xrd_n']})"
    )

    elapsed = time.perf_counter() - t0
    print("-" * 72)
    print(f"ALL CHECKS PASSED in {elapsed:.2f} s on {device}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
