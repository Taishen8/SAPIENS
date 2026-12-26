"""Encode peptide sequences into 5-dimensional SP5 physicochemical descriptor tensors."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Sequence

import numpy as np

from sapiens.model_engine.architecture import MAX_SEQ_LENGTH, NUM_DESCRIPTORS
from sapiens.paths import ASSEMBLY_PU_DIR


def load_sp5_table(path: Path | None = None) -> dict[str, np.ndarray]:
    """Load the 5 published physicochemical amino-acid scales (`SP5.csv`) as `{aa: float32[5]}`."""
    csv_path = path or (ASSEMBLY_PU_DIR / "SP5.csv")
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != NUM_DESCRIPTORS:
        raise ValueError(f"Expected {NUM_DESCRIPTORS} descriptor rows in {csv_path}, found {len(rows)}.")

    aa_cols = [col for col in rows[0].keys() if col != "Type"]
    table: dict[str, np.ndarray] = {}
    for aa in aa_cols:
        table[aa] = np.array([float(r[aa]) for r in rows], dtype=np.float32)
    return table


def encode_sequences(
    sequences: Sequence[str],
    max_length: int = MAX_SEQ_LENGTH,
    sp5_table: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert raw peptide sequences into zero-padded `float32 (N, max_length, 5)` features and `bool` masks (`True`=valid).

    Raises ValueError on empty sequences, sequences longer than `max_length`, or
    non-canonical amino-acid characters.
    """
    table = load_sp5_table() if sp5_table is None else sp5_table
    n = len(sequences)
    x = np.zeros((n, max_length, NUM_DESCRIPTORS), dtype=np.float32)
    mask = np.zeros((n, max_length), dtype=bool)

    for i, raw in enumerate(sequences):
        seq = raw.strip().upper()
        if not seq:
            raise ValueError(f"Empty sequence at index {i}.")
        if len(seq) > max_length:
            raise ValueError(f"Sequence '{seq}' exceeds max_length={max_length}.")
        for j, aa in enumerate(seq):
            if aa not in table:
                raise ValueError(f"Unsupported amino acid '{aa}' in sequence '{seq}'.")
            x[i, j] = table[aa]
            mask[i, j] = True
    return x, mask
