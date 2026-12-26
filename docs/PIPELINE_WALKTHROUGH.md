# Pipeline Walkthrough

This guide walks a new reader through the four stages of `sapiens` v2.0.0, explaining what each module does, which data files it reads, and what scientific assumptions are built in.

## Stage 1 — Data Engine (`src/sapiens/data_engine/`)

Purpose: turn unlabelled peptide literature into a validated self-assembly training set and check its topic coverage before model training.

- **`prompts.py`**: Loads `data/prompts/prompts.yaml` and formats a paper excerpt into the exact prompt used with DeepSeek-R1. Works completely offline.
- **`benchmark.py`**: Reads the 100-paper human-curated benchmark (`data/benchmark/`). Checks:
  - Consensus vote threshold sweep (`k = 1..20`); at `k = 9`, bootstrap precision (`vote9_bootstrap_ci.json`) is `0.893` (yes-only) and `0.855` (all labeled rows).
  - Semantic topic coverage across the 5,449-paper corpus: `12/12` clusters contain benchmark papers.
- **`spy_pu.py`**: Audits `data/assembly_pu/training_inputs.npz` (`29,663` Spy-PU assembly training rows = `90%` training split of the `32,959` leak-free dataset from `33,006` total, and `66` standardized internal catalytic peptides across `5` leave-one-round-out, **LORO**, experimental rounds) and loads the false-negative contamination stress test (`assembly_stress_metrics.csv`).

## Stage 2 — Model Engine (`src/sapiens/model_engine/`)

Purpose: learn a compact peptide sequence representation from self-assembly data and transfer it to the much smaller catalytic dataset (`n = 66`, `31` active, class prevalence `0.470`).

- **`features.py`**: Maps standard amino acids to the 5 published physicochemical amino-acid scales (**SP5**) in `data/assembly_pu/SP5.csv`, zero-pads to `max_length = 30`, and builds a boolean valid-residue mask. Non-standard characters, empty strings, and sequences longer than 30 residues raise explicit `ValueError` exceptions.
- **`architecture.py`**: A pre-norm 2-layer Transformer (`hidden_dim = 20`, `2` heads, `7,600` encoder parameters / `7,621` with the scalar head) followed by masked mean pooling over valid residues. It is intentionally small so it transfers from `29,663` assembly rows to `66` catalytic rows without severe overfitting and trains quickly on laptops (CPU or Apple Silicon MPS).
- **`train.py`**: Two steps:
  1. `train_assembly()`: Pretrains on binary self-assembly labels with class-balanced `BCEWithLogitsLoss`.
  2. `adapt_fixed_normalized()`: Fine-tunes on `log1p(relative apparent k_cat/K_M vs. IIQ)` (dimensionless; non-detected encoded as `0.0`) using Smooth L1 loss while replaying assembly batches (`ReplayStream`). Both losses are divided by their constant zero-prediction baseline loss before averaging 50/50, so neither task dominates because of units.
- **`evaluate.py`**: Recomputes metrics straight from the `87` bundled `.pt` checkpoints (`3` seeds `11, 29, 47` × `5` LORO folds). Always reports:
  - **Training-fold (in-sample) mean ± SD** across the 5 folds
  - **Held-out pooled** AUROC, **stepwise Average Precision** (`sklearn.metrics.average_precision_score`), and Spearman correlation
  - **Class prevalence** (`31/66 = 0.470`)
  - Frozen-encoder Ridge probe metrics (`data/assembly_pu/frozen_representation_probe_v5.csv`) to test whether the assembly representation helps even without end-to-end fine-tuning.
- **`predict.py`**: Averages the `3` canonical assembly checkpoints for `P(SA)` and all `15` canonical MTL checkpoints (`3` seeds × `5` folds) for the catalytic score, then attaches Rule 1 and Rule 2 annotations.

## Stage 3 — Agent & Design Rules (`src/sapiens/agent_engine/`)

Purpose: make Stage 2/3 candidate selection auditable offline and validate the two structural design rules with matched single-mutation pairs.

- **`validator.py`**: Enforces `data/agent_cache/agent_output.schema.json` plus scientific invariants:
  - Exact candidate count (`40` in Pass 1, `30` in Pass 2)
  - Contiguous 1-based ranks with unique candidate IDs and sequences
  - Zero external sources in `closed` runs
  - Every cited `internal_reference_id` exists in `internal_reference_66.csv`
- **`replay.py`**: Validates all `10` cached runs per pass (`5` closed + `5` retrieval) and computes cross-replicate consensus votes with zero API calls.
- **`live_runner.py`**: Optional OpenAI-compatible HTTP client using only Python's standard library (`urllib.request`). Raises a clear error if `OPENAI_API_KEY` is unset.
- **`rules.py`**: Implements the two rules for heptapeptides (`Zn²⁺`-binding `H-X-H` register at positions `P2`/`P4`):
  - **Rule 1 (`P7 = Ile`)**: Terminal hydrophobic anchor (C-terminal residue 7 is isoleucine). Tested by **Group O** (`P7 Ile -> Leu`) constitutional-isomer pairs in `group_o_pairs.csv` (`7/7` active parents drop).
  - **Rule 2 (`640 ≤ V(P1+P3+P5+P6) ≤ 700 Å³`)**: Summed Harpaz, Gerstein & Chothia (*Structure* **2**, 641–649, 1994) / Tsai flanking residue volumes. Tested by strictly fixed `P7 = Ile` single-mutation (Hamming distance `H = 1`) pairs in `rule2_p7i_matched_pairs.csv`, aggregated per unique parent to avoid pseudoreplication (`<640 Å³`: `11/11` parents drop, `30/30` pairs, two-sided paired Wilcoxon `p = 9.8 × 10⁻⁴`; `>700 Å³`: `10/12` parents drop, `16/20` pairs, two-sided paired Wilcoxon `p = 0.0093` when non-estimable mutants are imputed as `0.0 M⁻¹ s⁻¹`, or `7/10` unique parents (`11/15` pairs) when restricted to estimable pairs only).

## Stage 4 — Experimental Analysis (`src/sapiens/exp_analysis/`)

Purpose: reproduce kinetic fitting from raw absorbance curves and summarize structural characterization across the library.

- **`kinetics.py`**: Frozen two-stage `exp_softL1` pipeline calibrated to the `2026-12-08` (`261208`) *p*-nitrophenol (pNP) standard curve (`ε_405 · l = 8,145.1 M⁻¹`, `R² = 0.9966`, `[peptide] = 24.75 µM`):
  1. Stage 1 fits each blank-subtracted trace with `y(t) = b + v0 * tau * (-expm1(-t / tau))` using `soft_l1` loss scaled by a second-difference median absolute deviation (**MAD**) noise estimate (`Var = 6σ²`). Using `-expm1` prevents floating-point cancellation when `t << tau`.
  2. Stage 2 solves Michaelis-Menten parameters by variable projection over `ln(K_M)` with analytical non-negative `V_max(K_M)`. Replicates pass QC when all 4 traces converge with `v0 ≥ 0`, `K_M` stays off search bounds, and `R² ≥ 0.85`.
- **`spectroscopy.py`**: Computes three summary checks from curated CSVs:
  - CD β-sheet trough depth vs. apparent `k_cat/K_M` across `108` estimable heptapeptides
  - Paired `±Zn²⁺` ATR-FTIR amide I′ peak shift and FWHM narrowing across the `10` active hits
  - `+Zn²⁺` `4.7 Å` powder XRD ratio vs. apparent `k_cat/K_M` across the same `10` hits (including the `2026-12-18`, batch `261218`, resampled `IIQ` measurement)

## Design Choices Worth Knowing

- **Device portability (`src/sapiens/device.py`)**: Checks CUDA first, then probes masked Transformer execution on Apple Silicon `mps`, then falls back cleanly to `cpu`.
- **No relative-CWD assumptions (`src/sapiens/paths.py`)**: All loaders anchor paths to `src/sapiens/paths.py` so CLI commands work from any directory once installed with `pip install -e .`.
- **Why `data/` has no raw PDFs/AFM/TEM/XRD binaries**: Keeping Git at `~5.5 MiB` lets reviewers clone, install, and verify every reported metric in under a minute.
