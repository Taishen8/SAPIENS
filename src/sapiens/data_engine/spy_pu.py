"""Audit the leak-free Spy-PU self-assembly dataset and noise-stress metrics."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sapiens.paths import ASSEMBLY_PU_DIR


def load_stress_metrics(path: Path | None = None) -> pd.DataFrame:
    """Load Spy-PU false-negative contamination vs. matched deletion stress-test results.

    `operational_aupr` is stepwise average precision on the internal held-out benchmark.
    """
    csv_path = path or (ASSEMBLY_PU_DIR / "assembly_stress_metrics.csv")
    return pd.read_csv(csv_path)


def _require_condition_row(stress: pd.DataFrame, condition: str) -> pd.Series:
    sub = stress[stress["condition"] == condition]
    if sub.empty:
        raise ValueError(f"Missing stress-test condition '{condition}' in assembly_stress_metrics.csv.")
    return sub.iloc[0]


def audit_spy_pu_dataset(npz_path: Path | None = None) -> dict[str, Any]:
    """Verify tensor shapes, label balance, LORO rounds, and finite values in `training_inputs.npz`."""
    path = npz_path or (ASSEMBLY_PU_DIR / "training_inputs.npz")
    with np.load(path, allow_pickle=False) as data:
        asm_x = data["canonical_assembly_x"]
        asm_y = data["canonical_assembly_y"]
        cat_x = data["catalytic_x"]
        cat_y = data["catalytic_y"]
        cat_det = data["catalytic_detected"]
        cat_round = data["catalytic_round"]
        n_small_train = int(len(data["small_train_y"]))
        n_small_valid = int(len(data["small_valid_y"]))

    if asm_x.shape[0] != len(asm_y) or cat_x.shape[0] != len(cat_y):
        raise ValueError("Feature/label row-count mismatch in training_inputs.npz.")
    if not (np.isfinite(asm_x).all() and np.isfinite(asm_y).all()):
        raise ValueError("Non-finite values found in canonical assembly arrays.")
    if not (np.isfinite(cat_x).all() and np.isfinite(cat_y).all() and np.isfinite(cat_det).all()):
        raise ValueError("Non-finite values found in catalytic arrays.")

    # Verify the internal catalytic evaluation cohort has 5 leave-one-round-out folds
    rounds = sorted(int(r) for r in np.unique(cat_round))
    if len(rounds) != 5:
        raise ValueError(f"Expected 5 LORO rounds in catalytic_round, found {rounds}.")
    stress = load_stress_metrics()
    canon_row = _require_condition_row(stress, "canonical")
    fn5_row = _require_condition_row(stress, "fn_5pct")
    fn10_row = _require_condition_row(stress, "fn_10pct")
    shuf_row = _require_condition_row(stress, "shuffled")

    return {
        "assembly_total": int(len(asm_y)),
        "assembly_positives": int((asm_y == 1).sum()),
        "assembly_negatives": int((asm_y == 0).sum()),
        "assembly_pos_prevalence": float(asm_y.mean()),
        # 90/10 split of the 368-peptide literature benchmark (published368_original.csv)
        "published368_train": n_small_train,
        "published368_valid": n_small_valid,
        "catalytic_total": int(len(cat_y)),
        "catalytic_active": int((cat_det == 1).sum()),
        "catalytic_prevalence": float(cat_det.mean()),
        "loro_rounds": rounds,
        "stress_canonical_aupr": float(canon_row["operational_aupr"]),
        "stress_fn5_aupr": float(fn5_row["operational_aupr"]),
        "stress_fn10_aupr": float(fn10_row["operational_aupr"]),
        "stress_shuffled_aupr": float(shuf_row["operational_aupr"]),
    }
