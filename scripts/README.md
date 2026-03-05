# Pipeline Scripts

This directory contains scripts for running and testing the peptide pipeline.

## Scripts

### smoke_test_mhc.sh

Quick single-fold training smoke test to verify the MHC conda environment and basic training functionality.

```bash
bash scripts/smoke_test_mhc.sh
```

**Runtime:** ~1-2 minutes (CPU)

### smoke_test_review.sh

Full pipeline smoke test running stages 4-9 with smoke fixtures. Used to verify the entire reviewer pipeline works end-to-end.

```bash
bash scripts/smoke_test_review.sh
```

**Runtime:** ~5-10 minutes (CPU), ~2-5 minutes (GPU)

## smoke_test_review.sh Details

### Purpose

Validates the complete reviewer pipeline (stages 4-9) using minimal smoke fixtures. This ensures:
- All CLI commands work correctly
- Stage outputs are properly formatted
- Manifests are created for reproducibility
- Data flows correctly between stages

### Stages Executed

| Stage | Command | Description |
|-------|---------|-------------|
| 4 | `aggregate-votes` | Aggregates LLM voting results |
| 5 | `create-spy-dataset` | Creates PU learning dataset with spy samples |
| 6 | `train-classifier` | Trains single-fold classifier (1 epoch) |
| 6b | `infer-classifier` | Runs inference on stage1 dataset |
| 7 | `filter-likely-pos` | Filters likely positives for stage2 |
| 8 | `train-mtl` | Multi-task learning (may skip without GPU) |
| 9 | `screen-peptides` | Screens peptides (requires stage 8 model) |

### Expected Outputs

After running, you'll find outputs in `runs/smoke_YYYYMMDD_HHMMSS/`:

```
runs/smoke_20240101_120000/
├── stage4/
│   ├── manifest_aggregate_votes.json
│   ├── aggregated_dataset.csv
│   ├── voted.csv
│   └── summary.json
├── stage5/
│   ├── spy_dataset.csv
│   └── stage1_report.json
├── stage6_train/
│   └── models/
│       └── stage1_model_fold0.gz
├── stage6_infer/
│   └── predictions.csv
├── stage7/
│   └── stage2_dataset.csv
├── stage8/           # May be empty if skipped
│   └── models/
└── stage9/           # May be empty if skipped
    └── screened_peptides.csv
```

### Success Criteria

- **Core stages (4-7):** Must complete successfully
- **Stage 8 (train-mtl):** May skip without GPU or sufficient time
- **Stage 9 (screen-peptides):** Requires stage 8 model

Exit codes:
- `0`: Core stages completed successfully
- `1`: One or more core stages failed

### Troubleshooting

**"conda: command not found"**
- Ensure conda is installed and initialized
- Run `conda init bash` and restart your shell

**Stage 6 fails with CUDA error**
- The smoke config uses CPU by default
- Check `configs/training/smoke_single_fold.yaml` has `device: "cpu"`

**Stage 8 skipped**
- This is expected on CPU-only machines
- MTL training requires GPU for reasonable performance

**Import errors**
- Ensure the package is installed: `pip install -e .`
- Check Python path includes `src/`

**Stage 6 fails with "No such file or directory: SP113.csv"**
- The smoke config references feature files with relative paths
- Ensure `data/processed/SP113.csv` exists or update the config path

**Stage 5 fails with manifest error**
- Known issue: CLI tries to add non-existent report file to manifest
- The spy_dataset.csv is still created successfully

## Prerequisites

1. Conda environment `mhc` with required dependencies
2. Smoke fixtures in `data/fixtures/smoke/`:
   - `llm_results.jsonl`
   - `labeled_dataset.csv`
   - `unlabeled_pool.csv`
   - `hxh_heptapeptides.csv`
3. Config files in `configs/`:
   - `configs/training/smoke_single_fold.yaml`
   - `configs/pipeline/mtl_example.yaml`
