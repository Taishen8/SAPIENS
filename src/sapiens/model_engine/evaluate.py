"""Evaluate bundled SAPIENS v2 checkpoints with both training-fold and held-out metrics.

Each evaluation reports:
- **Training-fold (in-sample) mean ± SD** across the 5 leave-one-round-out folds
- **Held-out pooled** metrics across the exact same 66 standardized sequences
- **Stepwise Average Precision (AP)** (`sklearn.metrics.average_precision_score`)
  explicitly alongside **class prevalence** (`31 / 66 = 0.470`)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

from sapiens.model_engine.architecture import (
    N_FOLDS,
    SEEDS,
    SequenceEncoder,
    SequencePredictor,
    load_state_dict_safe,
)
from sapiens.paths import ASSEMBLY_PU_DIR, CHECKPOINTS_DIR


def evaluate_frozen_probe(probe_csv: Path | None = None) -> dict[str, dict[str, float]]:
    """Load ensemble-pooled frozen-encoder Ridge probe metrics (canonical vs. baselines)."""
    path = probe_csv or (ASSEMBLY_PU_DIR / "frozen_representation_probe_v5.csv")
    df = pd.read_csv(path)
    pooled = df[df["level"] == "ensemble_pooled"]
    out: dict[str, dict[str, float]] = {}
    for _, row in pooled.iterrows():
        out[str(row["condition"])] = {
            "heldout_auroc": float(row["AUROC"]),
            "heldout_ap_stepwise": float(row["AP"]),
            "heldout_spearman": float(row["Spearman"]),
            "train_fold_auroc_mean": float(row["train_AUROC_mean"]),
            "train_fold_auroc_sd": float(row["train_AUROC_sd"]),
            "train_fold_ap_mean": float(row["train_AP_mean"]),
            "train_fold_ap_sd": float(row["train_AP_sd"]),
        }
    return out


def _score_condition_checkpoints(
    condition: str,
    cat_x: np.ndarray,
    cat_mask: np.ndarray,
    cat_y: np.ndarray,
    cat_det: np.ndarray,
    cat_round: np.ndarray,
    device: torch.device,
    ckpt_dir: Path,
) -> dict[str, float]:
    """Run all 3-seed × 5-fold bundled checkpoints for `condition` and compute train-fold vs held-out metrics.

    `train_fold_*` averages per-seed metrics across the 3 seeds within each fold, then
    summarizes mean ± SD (`ddof=1`) across the 5 folds. (Note: `train_and_heldout_compact.csv`
    instead scores seed-averaged predictions per fold, so its in-sample train AUROC is slightly
    higher while held-out pooled metrics match identically.) `heldout_pooled_*` averages 3-seed
    predictions per sequence, then pools all 66 held-out sequences. AUROC/AP evaluate binary
    `cat_det`; Spearman evaluates continuous `cat_y` (dimensionless relative apparent `k_cat/K_M`
    vs. `IIQ`, with non-detected peptides encoded as `0.0`).
    """
    n = len(cat_det)
    oof_seed_preds = np.zeros((len(SEEDS), n), dtype=np.float64)
    fold_train_auroc, fold_train_ap, fold_train_rho = [], [], []

    tx = torch.from_numpy(cat_x).to(device)
    tm = torch.from_numpy(cat_mask).to(device)

    for s_idx, seed in enumerate(SEEDS):
        for fold in range(1, N_FOLDS + 1):
            ckpt_path = ckpt_dir / f"{condition}_seed{seed}_fold{fold}.pt"
            if not ckpt_path.exists():
                raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")
            model = SequencePredictor(SequenceEncoder()).to(device)
            model.load_state_dict(load_state_dict_safe(ckpt_path))
            model.eval()
            with torch.no_grad():
                # Checkpoints predict log1p(relative apparent k_cat/K_M vs. IIQ); invert to non-negative dimensionless fold.
                pred = torch.expm1(model(tx, tm)).clamp_min(0.0).cpu().numpy()

            heldout_idx = cat_round == fold
            train_idx = ~heldout_idx
            oof_seed_preds[s_idx, heldout_idx] = pred[heldout_idx]

            # Record in-sample training-fold metrics for this fold (seed-averaged below)
            fold_train_auroc.append(float(roc_auc_score(cat_det[train_idx], pred[train_idx])))
            fold_train_ap.append(float(average_precision_score(cat_det[train_idx], pred[train_idx])))
            fold_train_rho.append(float(spearmanr(cat_y[train_idx], pred[train_idx])[0]))

    # Ensemble average across the 3 seeds for each held-out sequence
    pooled_pred = oof_seed_preds.mean(axis=0)
    # Average per-seed training-fold metrics across the 3 seeds for each fold.
    # (train_and_heldout_compact.csv instead scores seed-averaged predictions per fold,
    # yielding slightly higher in-sample AUROC: 0.879 vs 0.858 for canonical.)
    f_auroc = np.array(fold_train_auroc).reshape(len(SEEDS), N_FOLDS).mean(axis=0)
    f_ap = np.array(fold_train_ap).reshape(len(SEEDS), N_FOLDS).mean(axis=0)
    f_rho = np.array(fold_train_rho).reshape(len(SEEDS), N_FOLDS).mean(axis=0)

    return {
        "n_catalytic": float(n),
        "class_prevalence": float(cat_det.mean()),
        "heldout_pooled_auroc": float(roc_auc_score(cat_det, pooled_pred)),
        "heldout_pooled_ap_stepwise": float(average_precision_score(cat_det, pooled_pred)),
        "heldout_pooled_spearman": float(spearmanr(cat_y, pooled_pred)[0]),
        "train_fold_auroc_mean": float(f_auroc.mean()),
        "train_fold_auroc_sd": float(f_auroc.std(ddof=1)),
        "train_fold_ap_mean": float(f_ap.mean()),
        "train_fold_ap_sd": float(f_ap.std(ddof=1)),
        "train_fold_spearman_mean": float(f_rho.mean()),
        "train_fold_spearman_sd": float(f_rho.std(ddof=1)),
    }


def evaluate_bundled_models(
    conditions: tuple[str, ...] = ("canonical", "catalytic_only", "published368_epochs", "shuffled"),
    device: torch.device | None = None,
    npz_path: Path | None = None,
    ckpt_dir: Path | None = None,
) -> dict[str, Any]:
    """Recompute 5-fold LORO metrics directly from bundled `.pt` checkpoints.

    The default tuple evaluates the 4 headline conditions (`published368_steps` checkpoints
    are also bundled and can be passed explicitly via `conditions`).
    """
    dev = device or torch.device("cpu")
    with np.load(npz_path or (ASSEMBLY_PU_DIR / "training_inputs.npz"), allow_pickle=False) as data:
        cat_x = data["catalytic_x"]
        cat_mask = data["catalytic_mask"]
        cat_y = data["catalytic_y"]
        cat_det = data["catalytic_detected"]
        cat_round = data["catalytic_round"]
    cdir = ckpt_dir or CHECKPOINTS_DIR

    results = {}
    for cond in conditions:
        results[cond] = _score_condition_checkpoints(
            cond, cat_x, cat_mask, cat_y, cat_det, cat_round, dev, cdir
        )

    return {
        "n_catalytic": int(len(cat_det)),
        "n_active": int((cat_det == 1).sum()),
        "class_prevalence": float(cat_det.mean()),
        "ap_definition": "stepwise (sklearn.metrics.average_precision_score)",
        "frozen_probe": evaluate_frozen_probe(),
        "loro_models": results,
    }
