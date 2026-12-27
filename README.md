# SAPIENS v2.0.1

Code, curated data, trained PyTorch checkpoints, cached LLM selection outputs, and kinetic analysis scripts for **SAPIENS** (self-assembling peptide discovery via assembly-informed multi-task learning and rule-guided design).

Everything needed to verify the pipeline runs **offline in under 60 seconds** on macOS (Apple Silicon), Linux, or Windows — no GPU, no API keys, and no external downloads required.

## Pipeline Overview

```text
  1. Data Engine          2. Model Engine            3. Agent & Rules         4. Exp. Analysis
  ------------------      ---------------------      -------------------      --------------------
  Literature prompts  ->  Spy-PU pretraining     ->  Candidate selection  ->  exp_softL1 pNPA fits
  >=9/20 LLM votes        2-layer Transformer        pass1 (40) / pass2 (30)  (batch 261208 cal.)
  12/12 topic cover       (7,600 params, 3 seeds)    Rule 1: P7 = Ile         CD / ATR-FTIR / XRD
  Spy-PU (90% split)      5-fold LORO transfer       Rule 2: 640-700 A^3      summary statistics
```

Key terms used below: **Spy-PU** = positive-unlabeled learning with hidden spy positives (`29,663` rows bundled = `90%` training split of the `32,959` leak-free dataset from `33,006` total); **MTL** = multi-task learning; **P(SA)** = predicted self-assembly probability; **LORO** = 5-fold leave-one-round-out cross-validation across standardized experimental rounds; **SP5** = 5 published physicochemical amino-acid scales per residue; **exp_softL1** = two-stage exponential progress-curve fit with robust soft-L1 loss; **Group O** = manuscript cohort of constitutional-isomer `P7 Ile -> Leu` substitution pairs; **H = 1** = Hamming distance 1 (single-residue substitution) keeping `P7 = Ile` fixed.

For a step-by-step guide to every module and assumption, see [docs/PIPELINE_WALKTHROUGH.md](docs/PIPELINE_WALKTHROUGH.md).

## Installation

Python `3.10`, `3.11`, or `3.12` is supported (`environment*.yml` uses Python `3.11`). Only 7 core runtime packages are required: `torch`, `numpy`, `scipy`, `pandas`, `scikit-learn`, `PyYAML`, and `jsonschema`.

### Option A: `pip` (recommended — Apple Silicon macOS, Linux, Windows)

```bash
git clone https://github.com/Taishen8/SAPIENS.git
cd SAPIENS
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -e ".[dev]"
```

> **Intel macOS (`x86_64`) note:** PyTorch stopped publishing official Intel macOS wheels after `2.2.2` (which requires `numpy<2`). Install `pip install "torch==2.2.2" "numpy<2"` first, then `pip install -e ".[dev]"`.

### Option B: Conda

```bash
# macOS Apple Silicon M1-M4 (Intel x86_64 Macs should use Option A with torch==2.2.2 and numpy<2)
conda env create -f environment_macos.yml
conda activate sapiens

# Linux / cross-platform
conda env create -f environment.yml
conda activate sapiens
```

> **Apple Silicon note:** `sapiens.device.resolve_device("auto")` verifies both op support and CPU-vs-MPS numerical parity on a deterministic 2-layer masked Transformer forward pass; if your PyTorch/macOS build lacks an MPS op or shows masked-attention numerical divergence (for example, `macOS 26.7.3` with `torch 2.16.0`), it prints a notice to `stderr` and falls back automatically to `cpu`. (CI runs on `macos-latest` [Apple Silicon], `macos-15-intel`, and `ubuntu-latest` with Python `3.11`.)

## Quickstart (< 60 s, Offline)

Run the end-to-end smoke test covering all four pipeline stages:

```bash
python smoke_test.py --device cpu
```

Use `--device auto` on Apple Silicon Macs to exercise MPS (with automatic CPU fallback), or `--device cpu` for strict CPU reproducibility. To run the unit test suite:

```bash
pytest -v
```

### Expected Smoke-Test Summary (verified offline on CPU)

```text
[1/4] Data Engine OK | 100-paper: 12/12 clusters, vote>=9 prec=0.893 (yes-only) / 0.855 (all) | Spy-PU n=29,663, fn5% AUPR=0.831
[2/4] Model Engine OK | n=66, prev=0.470 (31/66), AP=stepwise
      Frozen Ridge Probe  : HO AUROC=0.841, rho=+0.509 (train AUROC=0.923+/-0.050)
      Canonical MTL (LORO): HO AUROC=0.865, AP=0.849, rho=+0.591 (train AUROC=0.858+/-0.077)
      Catalysis-only      : HO AUROC=0.682, AP=0.686, rho=+0.202 (train AUROC=0.807+/-0.121)
      1-epoch train check : zero_loss=1.110 -> epoch1_loss=1.197 (brief warmup)
      Sample scoring      : N20 P(SA)=0.952, F6 P(SA)=0.937, IIQ P(SA)=0.948
[3/4] Agent & Rules OK | pass1=10 valid, pass2=10 valid | Rule 1 Group O: 7/7 drop | Rule 2 <640: 11/11, >700: 10/12
[4/4] Exp Analysis OK | Single representative curve fits (exp_softL1): F6=75.2 M^-1 s^-1 (R2=0.968), IIQ=128.3 M^-1 s^-1 (R2=0.979)
      Spectroscopy        : CD depth rho=+0.564 (n=108), FTIR 10/10 blue-shift (two-sided p=0.0020), FWHM 26.4->18.3 cm^-1 (p=0.0059), XRD 4.7A rho=+0.709 (n=10)
```

Shorthand: `yes-only` / `all` = precision over predicted-positive rows vs. all labeled rows (`vote9_bootstrap_ci.json`, `groundtruth_100_2.tsv`); `fn5%` = `5%` simulated false-negative contamination in the Spy-PU negative pool; `HO` = held-out pooled across the 66 standardized sequences; `prev` = positive-class prevalence (`31/66 = 0.470`); `AP` = stepwise average precision (`sklearn.metrics.average_precision_score`); `rho` = Spearman rank correlation against dimensionless relative apparent `k_cat/K_M` vs. `IIQ` (non-detected encoded as `0.0`); `train AUROC` = in-sample training-fold mean ± SD across the 5 LORO folds (averaged per seed within each fold; `train_and_heldout_compact.csv` instead scores seed-averaged predictions per fold). The `1-epoch train check` runs on a 512-row slice with a random-init Transformer and learning-rate warmup, so a slight rise from `zero_loss` is expected. The `F6`/`IIQ` kinetic numbers in `[4/4]` are single representative replicate curves bundled for quick verification (multi-replicate library means are listed under Calibration Standard below).

## CLI Commands

After `pip install -e .`, both `sapiens <command>` and `python -m sapiens <command>` are available:

| Command | What it does | Needs API key? |
|---|---|---|
| `sapiens benchmark` | Summarizes the 100-paper LLM vote-9 benchmark and Spy-PU dataset audit | No |
| `sapiens evaluate --device auto` | Recomputes train-fold mean ± SD and held-out LORO metrics from bundled `.pt` checkpoints | No |
| `sapiens predict IHVHLYI NHVHFII IHIHIQI` | Predicts self-assembly `P(SA)`, relative apparent `k_cat/K_M` vs. `IIQ`, and Rule 1/2 flags | No |
| `sapiens agent-replay --pass-number 1` | Schema-validates and aggregates cached Stage 2/3 agent JSON outputs (`pass1` or `pass2`) | No |
| `sapiens agent-run --prompt-file prompt.txt` | Optional live chat-completion call to any OpenAI-compatible endpoint | Yes (`OPENAI_API_KEY`) |
| `sapiens rules` | Recomputes Group O (`P7 I -> L`) and fixed-`P7=I` Rule 2 single-mutation statistics | No |
| `sapiens fit-kinetics` | Runs frozen `exp_softL1` fits on bundled raw `pNPA` progress curves | No |
| `sapiens spectroscopy` | Recomputes curated CD, paired `±Zn²⁺` ATR-FTIR, and `4.7 Å` XRD statistics | No |

### Optional Live LLM Usage

All validation and replay commands run offline. To send a self-contained prompt file to an OpenAI-compatible API (DeepSeek, OpenAI, or a local server), set:

```bash
export OPENAI_API_KEY="your-key-here"
export OPENAI_BASE_URL="https://api.deepseek.com/v1"   # optional; default: https://api.deepseek.com/v1
export SAPIENS_LLM_MODEL="deepseek-reasoner"           # optional; default: deepseek-reasoner
echo "List three design factors for Zn2+-binding H-X-H catalytic peptides." > test_prompt.txt
sapiens agent-run --prompt-file test_prompt.txt
```

*(Files under `data/agent_cache/prompts/` are archival Pass 1 prompt templates from the multi-file agent selection workflow and reference external CSV paths; use `sapiens agent-replay` to inspect cached Pass 1 and Pass 2 runs offline.)*

## Calibration Standard

All apparent catalytic efficiencies (`k_cat/K_M`, in `M⁻¹ s⁻¹`) and rate constants (`k_cat`) in `data/catalysis/` are calibrated to the empirical *p*-nitrophenol (pNP) standard curve measured on `2026-12-08` (internal `YYMMDD` batch code `261208`: `ε_405 · l = 8,145.1 M⁻¹`, `R² = 0.9966`):

- `IIQ` (`IHIHIQI`, `n = 105`): `k_cat/K_M = 94.65 ± 24.98 M⁻¹ s⁻¹`
- `F6` (initial-submission name `GW1`, `NHVHFII`, `n = 9`): `k_cat/K_M = 119.06 ± 41.16 M⁻¹ s⁻¹` (`1.26× IIQ`)
- `N20` (`IHVHLYI`, `n = 6`): `k_cat/K_M = 205.87 ± 58.30 M⁻¹ s⁻¹` (`2.18× IIQ`)

## Repository Structure

```text
.
├── src/sapiens/
│   ├── data_engine/     # Prompt loader, 100-paper benchmark, Spy-PU dataset audit
│   ├── model_engine/    # 2-layer Transformer (7,600 params), SP5 featurizer, train/eval/predict
│   ├── agent_engine/    # JSON Schema validator, offline replay, optional live client, Rule 1/2
│   ├── exp_analysis/    # Frozen exp_softL1 kinetics and CD/ATR-FTIR/XRD summaries
│   ├── device.py        # CUDA / Apple Silicon MPS (with probe) / CPU selector
│   ├── paths.py         # Repo-relative data and checkpoint path helpers
│   └── cli.py           # Unified `sapiens` command-line interface
├── data/                # Curated tables, cached agent outputs, and 87 checkpoints (5.1 MiB / 5.4 MB)
├── tests/               # Offline pytest suite covering all four stages and CLI
├── docs/                # Detailed pipeline walkthrough
├── .github/workflows/   # CI matrix on macos-latest, macos-15-intel, and ubuntu-latest
├── smoke_test.py        # Single-command end-to-end offline verification
├── CHANGELOG.md         # Changes from v1.0.0 to v2.0.1
├── CITATION.cff         # Citation metadata
└── LICENSE              # MIT License
```

See [data/README.md](data/README.md) for a file-by-file inventory. Large raw archives (literature PDFs/XMLs, AFM `.ibw` scans, TEM `.tif` frames, Rigaku 2D XRD frames, and >2,700 raw kinetic traces) are excluded from Git and deposited separately on Zenodo (`doi:10.5281/zenodo.XXXXXXX`).

## License & Citation

Released under the [MIT License](LICENSE). Citation metadata is provided in [CITATION.cff](CITATION.cff).
