# Peptide Self-Assembly Prediction Pipeline

A reproducible machine learning pipeline for predicting peptide self-assembly properties using LLM-guided data mining, PU (Positive-Unlabeled) learning, and multi-task learning.

## Overview

This pipeline implements a 10-stage workflow for peptide design:

1. **extract-papers** - Extract peptide sequences from scientific papers (manual step)
2. **generate-prompts** - Generate LLM prompts from extracted sequences
3. **validate-llm-results** - Validate LLM batch inference outputs
4. **aggregate-votes** - Majority voting to create reliable training data
5. **create-spy-dataset** - Create PU learning dataset with spy samples
6. **train-classifier** - Train initial classifier on spy dataset
7. **infer-classifier** - Generate predictions for spy threshold calibration
8. **filter-likely-pos** - Filter likely positives using spy threshold
9. **train-mtl** - Multi-task learning (self-assembly, kcat/Km, reconstruction)
10. **screen-peptides** - Screen peptide libraries using trained model

**Status**: Stages 4-9 are fully automated and tested. Stages 1-3 require manual intervention or external LLM API access.

## Quick Start

```bash
# Install dependencies
pip install -e .

# Run smoke test (stages 4-9)
bash scripts/smoke_test_review.sh

# Run individual stage
python -m peptide_pipeline aggregate-votes --help
```

## Pipeline Architecture

```
Raw Papers (PDF) → Extracted Sequences → LLM Prompts → LLM Results
                                                          ↓
Ground Truth ← Validated Votes ← Majority Voting ← Parsed Results
                                                          ↓
Spy Dataset ← PU Learning ← Spy Threshold ← Classifier Training
                                                          ↓
MTL Model ← Multi-Task Training ← Filtered Positives
                                                          ↓
Screened Peptides ← Peptide Screening
```

## Data

### Included Data Files

- `data/votes/r1_20_vote9.csv` - Sequences with ≥9/20 votes (reliable set)
- `data/votes/voted_table.csv` - Complete voting results
- `data/ground_truth/groundtruth_100.tsv` - Validation dataset
- `data/processed/SP5.csv`, `SP113.csv` - Chemical-physical feature matrices
- `data/fixtures/smoke/` - Small test datasets for verification

### Data Provenance

**Voting Results**: Generated from 20 rounds of LLM inference on peptide sequences extracted from scientific literature. Each sequence received 20 independent predictions; sequences with ≥9 positive votes are considered reliable.

**Ground Truth**: 100 manually curated sequences with verified self-assembly properties.

**Feature Files**: Chemical-physical property matrices (5-113 features) for amino acid encoding.

## Usage Examples

### Stage 4: Aggregate Votes

```bash
python -m peptide_pipeline aggregate-votes \
    --run-dir ./runs/stage4 \
    --input data/votes/llm_results.jsonl \
    --voting-thresh 9
```

### Stage 5: Create Spy Dataset

```bash
python -m peptide_pipeline create-spy-dataset \
    --run-dir ./runs/stage5 \
    --labeled-path data/votes/voted_table.csv \
    --unlabeled-path data/fixtures/smoke/unlabeled_pool.csv \
    --spy-ratio 0.1
```

### Stage 6: Train Classifier

```bash
python -m peptide_pipeline train-classifier \
    --run-dir ./runs/stage6 \
    --config configs/training/smoke_single_fold.yaml \
    --data ./runs/stage5/spy_dataset.csv
```

### Stage 9: Screen Peptides

```bash
python -m peptide_pipeline screen-peptides \
    --run-dir ./runs/stage9 \
    --input data/fixtures/smoke/hxh_heptapeptides.csv \
    --model-dir ./runs/stage8/models
```

## Repository Structure

```
.
├── src/
│   ├── peptide_pipeline/     # Pipeline CLI and stage implementations
│   ├── training/             # Training system (Trainer, configs, losses)
│   ├── models/               # Model architectures (Transformer, CNN, LSTM, GRU)
│   ├── data/                 # Data loading and datasets
│   └── utils/                # Utility functions
├── data/
│   ├── votes/                # LLM voting results
│   ├── ground_truth/         # Validation datasets
│   ├── fixtures/smoke/       # Test fixtures
│   └── processed/            # Feature files
├── configs/                  # Training configurations
├── scripts/                  # Smoke test and utility scripts
├── pyproject.toml           # Package configuration
└── README.md                # This file
```

## Methodology

### PU Learning with Spy Sets

The pipeline uses a two-stage PU learning approach:

1. **Stage 1**: Mix labeled positives with unlabeled data. Label a subset of positives as "spies" (marked as negative).
2. **Threshold Calibration**: Train classifier and use spy predictions to determine threshold for identifying likely positives in unlabeled set.
3. **Stage 2**: Remove spies and likely positives, train final model on cleaned dataset.

### Multi-Task Learning

The final model jointly predicts:
- **Self-assembly (sa)**: Binary classification (YES/NO)
- **kcat/Km**: Regression (enzyme kinetics)
- **Sequence reconstruction**: Auxiliary task for representation learning

## Requirements

- Python 3.9+
- PyTorch 2.0+
- CUDA 11.8+ (for GPU training)
- See `requirements.txt` for full dependencies

## Limitations

- **Sequence Length**: Optimized for peptides 7-30 amino acids
- **Amino Acids**: Standard 20 amino acids only
- **GPU Memory**: MTL training requires ~8GB GPU memory
- **Stages 1-3**: Require manual execution or external LLM API

## Citation

If you use this pipeline, please cite:

```
[Paper citation will be added upon publication]
```

## License

[License information to be added]

## Contact

For questions or issues, please open a GitHub issue.
