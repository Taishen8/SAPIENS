# Smoke Test Fixtures

Minimal datasets for quick pipeline validation. These fixtures allow reviewers to run the entire peptide self-assembly prediction pipeline without needing full datasets.

## Purpose

These fixtures enable:
- Quick end-to-end pipeline testing
- CI/CD validation
- Reviewer verification without large data downloads
- Development iteration with fast feedback

## Files

### `llm_results.jsonl` (Stage 4 Input)
- **Purpose**: Simulated LLM batch API responses for aggregate-votes stage
- **Format**: JSONL with OpenAI Batch API response schema
- **Entries**: 40 papers with peptide extraction results
- **Schema**:
  ```json
  {
    "custom_id": "paper_name",
    "response": {
      "body": {
        "choices": [{
          "message": {
            "content": "| Peptide Sequence | N-term | C-term | Self-Assembly |..."
          }
        }]
      }
    }
  }
  ```
- **Content**: Mix of self-assembling (YES) and non-assembling (NO) peptides
- **Size**: ~16KB

### `labeled_dataset.csv` (Stage 5 Input)
- **Purpose**: Labeled dataset for PU learning spy dataset creation
- **Format**: CSV with comment header
- **Rows**: 75 sequences (25 YES, 50 NO)
- **Columns**:
  - `seq`: Peptide sequence (valid amino acids only)
  - `sa`: Self-assembly label (YES/NO)
  - `kcat/Km`: Catalytic efficiency (float or empty for NO samples)
- **Size**: ~4KB

### `unlabeled_pool.csv` (Stage 5 Input)
- **Purpose**: Unlabeled sequences for PU learning
- **Format**: CSV with comment header
- **Rows**: 280 sequences
- **Columns**:
  - `seq`: Peptide sequence (7-30 amino acids)
- **Sequence lengths**: Varied (7-14 amino acids)
- **Size**: ~4KB

### `hxh_heptapeptides.csv` (Stage 9 Input)
- **Purpose**: HXH motif heptapeptides for final screening
- **Format**: CSV with comment header
- **Rows**: 390 sequences
- **Pattern**: X-H-X-X-X-H-X where X is any amino acid, H is Histidine
- **Columns**:
  - `seq`: Heptapeptide sequence
- **Size**: ~4KB

## File Statistics

| File | Rows | Size |
|------|------|------|
| llm_results.jsonl | 40 | ~16KB |
| labeled_dataset.csv | 75 | ~4KB |
| unlabeled_pool.csv | 280 | ~4KB |
| hxh_heptapeptides.csv | 390 | ~4KB |
| **Total** | - | **~28KB** |

## Valid Amino Acids

All sequences use only valid amino acids:
```
ACDEFGHIKLMNPQRSTVWY
```

## Pipeline Coverage

These fixtures cover the following pipeline stages:

| Stage | Command | Input Fixture |
|-------|---------|---------------|
| 4 | `aggregate-votes` | llm_results.jsonl |
| 5 | `create-spy-dataset` | labeled_dataset.csv, unlabeled_pool.csv |
| 6 | `train-classifier` | (output from stage 5) |
| 6 | `infer-classifier` | (output from stage 5) |
| 7 | `filter-likely-pos` | (output from stage 6) |
| 8 | `train-mtl` | (output from stage 7) |
| 9 | `screen-peptides` | hxh_heptapeptides.csv |

## Usage Examples

### Run aggregate-votes (Stage 4)
```bash
# Note: Use --voting-thresh 1 for smoke tests since each paper appears once
# Production uses --voting-thresh 9 with multiple LLM runs
peptide_pipeline aggregate-votes \
  --run-dir ./runs/smoke_test \
  --input data/fixtures/smoke/llm_results.jsonl \
  --voting-thresh 1 \
  --seed 42
```

### Run create-spy-dataset (Stage 5)
```bash
peptide_pipeline create-spy-dataset \
  --run-dir ./runs/smoke_test \
  --labeled-path data/fixtures/smoke/labeled_dataset.csv \
  --unlabeled-path data/fixtures/smoke/unlabeled_pool.csv \
  --spy-ratio 0.1 \
  --seed 42
```

### Run screen-peptides (Stage 9)
```bash
peptide_pipeline screen-peptides \
  --run-dir ./runs/smoke_test \
  --input data/fixtures/smoke/hxh_heptapeptides.csv \
  --model-dir ./models/ \
  --seed 42
```

## Generation Notes

- **llm_results.jsonl**: Manually crafted to simulate realistic LLM extraction results with consistent voting patterns
- **labeled_dataset.csv**: Synthetic sequences with alternating patterns for YES samples, homopolymers for NO samples
- **unlabeled_pool.csv**: Systematic permutations of amino acid sequences at various lengths
- **hxh_heptapeptides.csv**: Systematic enumeration of HXH motif patterns with varied flanking residues

## Validation

To verify fixtures are parseable:

```bash
# Test aggregate-votes parsing (use voting-thresh 1 for smoke tests)
peptide_pipeline aggregate-votes \
  --run-dir /tmp/smoke_validate \
  --input data/fixtures/smoke/llm_results.jsonl \
  --voting-thresh 1

# Check outputs
cat /tmp/smoke_validate/summary.json
```

Expected output:
```json
{
  "stage": "aggregate-votes",
  "voting_threshold": 1,
  "input_files": ["data/fixtures/smoke/llm_results.jsonl"],
  "voted_count": 220,
  "dataset_count": 29,
  "unique_sequences": 29
}
```

- `voted_count`: Number of (paper, sequence, label) tuples passing threshold
- `dataset_count`: Number of unique sequences in final dataset
- `unique_sequences`: Deduplicated sequence count

## Notes on Voting Threshold

The production pipeline uses `--voting-thresh 9` which requires at least 9 independent LLM runs to agree on a sequence. For smoke testing with this minimal fixture:

- Use `--voting-thresh 1` to see all extracted sequences
- The fixture contains 40 papers, each appearing once
- Core sequences (IHIHIQI, FKFEFKFE, KLVFFAE, etc.) appear in all 40 papers
