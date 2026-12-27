# Changelog

All notable changes between the initial submission release (`v1.0.0`, package `peptide-pipeline`) and the revised release (`v2.0.0`, package `sapiens-peptides`) are documented here.

## [2.0.1] — 2026-12-27

### Fixed
- **Deterministic CPU/MPS numerical parity probe (`sapiens.device`):** Upgraded `_probe_mps_masked_transformer()` to compare a non-zero 2-layer pre-norm masked `TransformerEncoder` forward pass on MPS against CPU (`atol=1e-3, rtol=1e-3`). This catches silent masked-attention numerical divergence observed on `macOS 26.7.3` + `torch 2.16.0` and automatically falls back to CPU with a `stderr` notice, while preserving native MPS acceleration on verified builds (`macOS 15.8.3` + `torch 2.16.0`).
- **Expanded CI matrix (`.github/workflows/ci.yml`):** Added `macos-latest` (Apple Silicon `arm64`) alongside `macos-15-intel` (`x86_64`) and `ubuntu-latest` on Python `3.11`.

## [2.0.0] — 2026-12-26

### Major Additions
- **Full 4-stage pipeline in one package (`src/sapiens/`):**
  - `data_engine`: Literature prompt loader (`prompts.yaml`), 100-paper vote-9 benchmark & 12-cluster semantic coverage audit, and Spy-PU tensor + contamination stress-test audit.
  - `model_engine`: Compact 2-layer `SequenceEncoder` (`hidden_dim=20`, `7,600` encoder params), `SP5` featurizer, two-stage pretraining + fixed-normalized multi-task LORO adaptation, frozen-probe evaluation, and sequence scoring CLI.
  - `agent_engine`: Offline JSON Schema validator & cached replay for `pass1` and `pass2` selection runs (`20` runs total), optional stdlib `urllib` OpenAI-compatible live client, and Rule 1 (`P7=Ile`, Group O) / Rule 2 (`640–700 Å³`, fixed `P7=I`) validation modules.
  - `exp_analysis`: Frozen two-stage `exp_softL1` kinetic pipeline calibrated to the empirical `2026-12-08` (`261208`) pNP standard curve (`ε_405 · l = 8,145.1 M⁻¹`, `R² = 0.9966`), plus CD / paired `±Zn²⁺` ATR-FTIR / `4.7 Å` XRD summary calculations (including the `2026-12-18`, batch `261218`, resampled `IIQ` XRD data).
- **Bundled checkpoints & curated datasets (`data/`, `5.1 MiB` / `5.4 MB` total):**
  - Added all `87` trained PyTorch `.pt` state dicts (`3.4 MiB` / `3.5 MB`) across `canonical`, `shuffled`, `published368_steps`, `published368_epochs`, and `catalytic_only` (`3` seeds × `5` LORO folds + assembly pretraining heads for the 4 pretrained conditions).
  - Added cleaned cached `pass1`/`pass2` agent outputs (local paths and credentials removed), single representative raw `pNPA` progress curves (`F6` and `IIQ`), and curated spectroscopy/matched-pair CSVs.
- **Cross-platform verification:**
  - Replaced bash-only `scripts/smoke_test_review.sh` with Python `smoke_test.py` (`< 60 s` on CPU/MPS, zero API keys).
  - Added offline `pytest` suite (`tests/`) covering all four stages.
  - Added GitHub Actions CI matrix (`.github/workflows/ci.yml`) testing `macos-15-intel` and `ubuntu-latest` on Python `3.11`.
  - Added `sapiens.device.resolve_device()` with an explicit masked-Transformer MPS probe and automatic CPU fallback for Apple Silicon Macs.
- **Added `MIT` `LICENSE`, `CITATION.cff`, `environment_macos.yml`, `environment.yml`, and `docs/PIPELINE_WALKTHROUGH.md`.**
- Unified CLI entry point (`sapiens` / `python -m sapiens`).

### Removed / Fixed (v1.0.0 → v2.0.0)
- **Removed `nni>=2.10`** from `pyproject.toml` and `requirements` (previously broke installation on Apple Silicon arm64 and Python 3.12).
- **Removed unused heavy dependencies** (`polars`, `torchvision`, `transformers`, `tensorboard`, `optuna`, `matplotlib`, `seaborn`, `joblib`, `tqdm`), cutting runtime dependencies from 16 to 7 cross-platform packages (`torch`, `numpy`, `scipy`, `pandas`, `scikit-learn`, `PyYAML`, `jsonschema`).
- **Removed stale conda/GPU assumptions:** v1.0.0 `scripts/smoke_test_review.sh` assumed a private author conda environment and documentation overstated training requirements as ~8 GB GPU memory (the actual 2-layer encoder has `7,600` parameters and trains on CPU/MPS in seconds).
- **Expanded model evaluation reporting:** Always prints training-fold mean ± SD alongside held-out pooled metrics, explicitly identifies stepwise Average Precision, and reports class prevalence (`31/66 = 0.470`).

## [1.0.0] — Initial Submission Archive
- Archived upstream as Git tag `v1.0-initial-submission` (package `peptide-pipeline` `0.1.0`, stages 4–9 workflow with `data/votes/` and `data/fixtures/smoke/`).
