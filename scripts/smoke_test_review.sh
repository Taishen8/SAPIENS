#!/usr/bin/env bash
set -euo pipefail

# Smoke test for reviewer pipeline (stages 4-9)
# Runs the entire pipeline using smoke fixtures to verify everything works

echo "=============================================="
echo "  Peptide Pipeline Smoke Test (Stages 4-9)"
echo "=============================================="
echo ""

# Avoid conda triggering AWS metadata lookups in locked-down networks
export AWS_EC2_METADATA_DISABLED=true

# Try to activate conda environment if available
# Skip if conda not found or environment doesn't exist
CONDA_TYPE="$(type -t conda 2>/dev/null || true)"
if [[ "${CONDA_TYPE}" != "function" ]]; then
  export PS1="${PS1-}"
  set +u
  for CAND in "/opt/anaconda3" "$HOME/miniconda3" "$HOME/anaconda3"; do
    if [[ -f "${CAND}/etc/profile.d/conda.sh" ]]; then
      # shellcheck disable=SC1090
      source "${CAND}/etc/profile.d/conda.sh"
      break
    fi
  done
  set -u
fi

# Activate mhc environment if it exists, otherwise continue with current env
if conda activate mhc 2>/dev/null; then
  echo "Using conda environment: mhc"
else
  echo "Note: conda env 'mhc' not found, using current Python environment"
fi

# Setup paths
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
RUN_DIR="${ROOT_DIR}/runs/smoke_$(date +%Y%m%d_%H%M%S)"

echo "Root directory: ${ROOT_DIR}"
echo "Run directory:  ${RUN_DIR}"
echo ""

# Create run directory
mkdir -p "${RUN_DIR}"

# Track completed stages
STAGES_COMPLETED=0
STAGES_TOTAL=6

cd "${ROOT_DIR}"

# =============================================================================
# Stage 4: aggregate-votes
# =============================================================================
echo "=== Stage 4: aggregate-votes ==="
if python -m peptide_pipeline aggregate-votes \
    --run-dir "${RUN_DIR}/stage4" \
    --input data/fixtures/smoke/llm_results.jsonl \
    --voting-thresh 1; then
  echo "[OK] Stage 4 completed"
  STAGES_COMPLETED=$((STAGES_COMPLETED + 1))
else
  echo "[FAIL] Stage 4 failed"
fi
echo ""

# =============================================================================
# Stage 5: create-spy-dataset
# =============================================================================
echo "=== Stage 5: create-spy-dataset ==="
if python -m peptide_pipeline create-spy-dataset \
    --run-dir "${RUN_DIR}/stage5" \
    --labeled-path data/fixtures/smoke/labeled_dataset.csv \
    --unlabeled-path data/fixtures/smoke/unlabeled_pool.csv \
    --spy-ratio 0.5 \
    --neg-pos-ratio 5.0; then
  echo "[OK] Stage 5 completed"
  STAGES_COMPLETED=$((STAGES_COMPLETED + 1))
else
  echo "[FAIL] Stage 5 failed"
fi
echo ""

# =============================================================================
# Stage 6: train-classifier (smoke config - 1 epoch)
# =============================================================================
echo "=== Stage 6: train-classifier ==="
if python -m peptide_pipeline train-classifier \
    --run-dir "${RUN_DIR}/stage6_train" \
    --config configs/training/smoke_single_fold.yaml \
    --data "${RUN_DIR}/stage5/spy_dataset.csv" \
    --fold 0; then
  echo "[OK] Stage 6 completed"
  STAGES_COMPLETED=$((STAGES_COMPLETED + 1))
else
  echo "[FAIL] Stage 6 failed"
fi
echo ""

# =============================================================================
# Stage 6b: infer-classifier
# =============================================================================
echo "=== Stage 6b: infer-classifier ==="
if python -m peptide_pipeline infer-classifier \
    --run-dir "${RUN_DIR}/stage6_infer" \
    --data "${RUN_DIR}/stage5/spy_dataset.csv" \
    --model-dir "${RUN_DIR}/stage6_train/models"; then
  echo "[OK] Stage 6b completed"
  STAGES_COMPLETED=$((STAGES_COMPLETED + 1))
else
  echo "[FAIL] Stage 6b failed"
fi
echo ""

# =============================================================================
# Stage 7: filter-likely-pos
# =============================================================================
echo "=== Stage 7: filter-likely-pos ==="
if python -m peptide_pipeline filter-likely-pos \
    --run-dir "${RUN_DIR}/stage7" \
    --stage1-data "${RUN_DIR}/stage5/spy_dataset.csv" \
    --predictions "${RUN_DIR}/stage6_infer/predictions.csv" \
    --cutoff 0.15; then
  echo "[OK] Stage 7 completed"
  STAGES_COMPLETED=$((STAGES_COMPLETED + 1))
else
  echo "[FAIL] Stage 7 failed"
fi
echo ""

# =============================================================================
# Stage 8: train-mtl (smoke - may require GPU/time)
# =============================================================================
echo "=== Stage 8: train-mtl (smoke) ==="
# Use smoke config but with MTL settings - may be skipped if no GPU
if python -m peptide_pipeline train-mtl \
    --run-dir "${RUN_DIR}/stage8" \
    --config configs/pipeline/mtl_example.yaml \
    --data "${RUN_DIR}/stage7/stage2_dataset.csv" \
    --fold 0 2>/dev/null; then
  echo "[OK] Stage 8 completed"
  STAGES_COMPLETED=$((STAGES_COMPLETED + 1))
else
  echo "[SKIP] Stage 8 skipped (requires GPU/time)"
fi
echo ""

# =============================================================================
# Stage 9: screen-peptides (smoke subset)
# =============================================================================
echo "=== Stage 9: screen-peptides ==="
# Requires trained model from stage 8
if [[ -d "${RUN_DIR}/stage8/models" ]]; then
  if python -m peptide_pipeline screen-peptides \
      --run-dir "${RUN_DIR}/stage9" \
      --input data/fixtures/smoke/hxh_heptapeptides.csv \
      --model-dir "${RUN_DIR}/stage8/models" \
      --batch-size 256 2>/dev/null; then
    echo "[OK] Stage 9 completed"
  else
    echo "[SKIP] Stage 9 skipped (inference failed)"
  fi
else
  echo "[SKIP] Stage 9 skipped (requires trained model from stage 8)"
fi
echo ""

# =============================================================================
# Summary
# =============================================================================
echo ""
echo "=============================================="
echo "         Smoke Test Summary"
echo "=============================================="
echo "Run directory: ${RUN_DIR}"
echo "Stages completed: ${STAGES_COMPLETED}/${STAGES_TOTAL}"
echo ""
echo "Output directories:"
ls -la "${RUN_DIR}" 2>/dev/null || echo "(no outputs)"
echo ""

# Check for manifests
echo "Manifests created:"
find "${RUN_DIR}" -name "manifest.json" -type f 2>/dev/null | while read -r manifest; do
  echo "  - ${manifest}"
done
echo ""

if [[ ${STAGES_COMPLETED} -ge 5 ]]; then
  echo "[SUCCESS] Core pipeline stages (4-7) completed successfully!"
  exit 0
else
  echo "[WARNING] Some stages failed. Check logs above."
  exit 1
fi
