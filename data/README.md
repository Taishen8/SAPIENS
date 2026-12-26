# Bundled Data & Checkpoints (`5.1 MiB` / `5.4 MB` total)

Every file inside `data/` is lightweight, self-contained, and cleaned (local paths and credentials removed) so that `python smoke_test.py`, `pytest`, and all CLI commands run offline with zero API keys or external downloads.

## Calibration Standard
All apparent catalytic rate constants ($k_{\text{cat}}$) and catalytic efficiencies ($k_{\text{cat}}/K_{\text{M}}$) in `data/catalysis/` are expressed on the **empirical *p*-nitrophenol (pNP) standard curve measured on `2026-12-08`** (batch code `261208`: $\varepsilon_{405}\cdot l = 8,145.1\ \text{M}^{-1}$, $R^2 = 0.9966$, `16` concentrations $\times$ `3` wells, `25 mM` Tris-HCl pH `8.0`, `200 µL` well volume). Reference benchmark values:
- `IIQ` (`IHIHIQI`, $n = 105$): `94.65 ± 24.98 M⁻¹ s⁻¹`
- `F6` (internal alias `GW1`, `NHVHFII`, $n = 9$): `119.06 ± 41.16 M⁻¹ s⁻¹` (`1.26× IIQ`)
- `N20` (`IHVHLYI`, $n = 6$): `205.87 ± 58.30 M⁻¹ s⁻¹` (`2.18× IIQ`)

## Folder Guide

| Subfolder | Contents | Key Files |
|---|---|---|
| `prompts/` | Archival DeepSeek-R1 literature-mining prompt specification (preserved verbatim, incl. historical formatting and `example_prompt` stub) | `prompts.yaml` |
| `benchmark/` | 100-paper extraction validation & semantic topic coverage (`benchmark_threshold_metrics.csv` includes both `groundtruth_100.tsv` sweep and `groundtruth_100_2.tsv` audit rows; raw `.tsv` label files are in Zenodo; `text_coverage_metrics.json` records `5,449` recovered abstracts of `5,606` stated corpus papers) | `benchmark_threshold_metrics.csv`, `benchmark_metric_grains.csv`, `semantic_cluster_coverage.csv`, `text_coverage_metrics.json`, `vote9_bootstrap_ci.json` |
| `assembly_pu/` | Leak-free Spy-PU training tensors (`29,663` rows = `90%` training split of the `32,959` leak-free dataset from `33,006` total; `catalytic_y` is dimensionless relative apparent `k_cat/K_M` vs. `IIQ`, non-detected = `0.0`), SP5 literature scales, semicolon-delimited `published368_original.csv` (`sep=";"`), frozen probe & LORO summary tables (seed-averaged predictions scored per fold), noise stress metrics | `training_inputs.npz`, `SP5.csv`, `published368_original.csv`, `train_and_heldout_compact.csv`, `assembly_stress_metrics.csv`, `frozen_representation_probe_v5.csv`, `frozen_joint_manifold_v5.csv` |
| `catalysis/` | Empirical `pNP` calibration (`261208`), single representative raw `pNPA` progress curves (`F6`, `IIQ`), curated 153-heptapeptide CD + kinetics table, Group `O` & Rule 2 matched pairs, paired `±Zn²⁺` ATR-FTIR/XRD summary (incl. `2026-12-18` resampled `IIQ` XRD, batch `261218`) | `pnp_calibration_261208.csv`, `sample_pnpa_traces.csv`, `library_153_heptapeptides_curated.csv`, `sequence_summary_calibrated.csv`, `group_o_pairs.csv`, `rule2_p7i_matched_pairs.csv`, `spectroscopy_ftir_xrd_10.csv` |
| `agent_cache/` | Archival Pass 1 prompt templates (Pass 2 templates omitted; templates list the 14,852-row blinded full-space `H-X-H` candidate CSV, distinct from the 10,436-candidate Stage 2 `K` AI-enriched pool in Fig. 4a, where `Sep07_K` had `59`/`63` unique nominations; cached JSON runs contain `89`/`88` unique sequences in Pass 1 and `60`/`58` in Pass 2), JSON output schema, internal reference pool & context notes, and cleaned cached outputs (`pass1`/`pass2`) | `agent_output.schema.json`, `internal_reference_66.csv`, `assay_context.md`, `internal_reference_notes.md`, `prompts/`, `outputs_pass1/`, `outputs_pass2/` |
| `checkpoints/` | All `87` saved model weights (`.pt` state dicts; `3.4 MiB` / `3.5 MB` total): `canonical` (main LLM+Spy-PU condition), `shuffled`, `published368_steps`, and `published368_epochs` each have `18` files (`3` seeds × `5` LORO folds + `3` assembly pretraining heads), and `catalytic_only` has `15` files (`3` seeds × `5` LORO folds; no assembly pretraining). The two 368-peptide literature baselines compare `published368_original.csv` under step-matched vs. epoch-matched training budgets. | `canonical_seed{11,29,47}_assembly.pt`, `canonical_seed{11,29,47}_fold{1..5}.pt`, etc. |

## Large Raw Archives (Excluded from Git)
To keep cloning fast, the following raw archives are excluded from Git and deposited separately with the manuscript Source Data / Zenodo archive (`doi:10.5281/zenodo.XXXXXXX`):
- Raw literature PDF/XML full-texts (`~1.3 GB`)
- Raw tapping-mode AFM `.ibw` scans (`80` scans), 16-bit negative-stain TEM `.tif` micrographs (`95` frames), and raw Rigaku 2D XRD scattering frames
- Full plate-reader raw `.txt`/`.xlsx` kinetic trace archive (`> 2,700` traces)
