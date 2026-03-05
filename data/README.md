# Data Directory

This directory contains the data files needed to reproduce the paper results.

## Structure

- `votes/` - LLM voting results and aggregated sequences
  - `r1_20_vote9.csv` - Sequences with ≥9/20 votes (reliable set)
  - `voted_table.csv` - Complete voting results

- `ground_truth/` - Validation datasets
  - `groundtruth_100.tsv` - Ground truth validation set
  - `groundtruth_100_2.tsv` - Extended validation set

- `fixtures/smoke/` - Small test datasets for smoke testing
  - `chemphy_features.csv` - Chemical-physical features
  - `hxh_heptapeptides.csv` - HXH motif heptapeptides for screening
  - `labeled_dataset.csv` - Small labeled dataset
  - `llm_results.jsonl` - Sample LLM results
  - `unlabeled_pool.csv` - Unlabeled sequences

- `processed/` - Processed feature files
  - `SP5.csv`, `SP113.csv` - Chemical-physical feature matrices
  - `PU_stage2_1202.csv` - Stage 2 dataset

## Verification

Run `bash scripts/smoke_test_review.sh` to verify the pipeline works end-to-end.
