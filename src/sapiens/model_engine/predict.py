"""Score arbitrary peptide sequences using the bundled canonical SAPIENS ensemble."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import nn

from sapiens.agent_engine.rules import annotate_sequence_rules
from sapiens.model_engine.architecture import (
    HIDDEN_DIM,
    N_FOLDS,
    SEEDS,
    SequenceEncoder,
    SequencePredictor,
    load_state_dict_safe,
)
from sapiens.model_engine.features import encode_sequences
from sapiens.paths import CHECKPOINTS_DIR


def score_sequences(
    sequences: Sequence[str],
    device: torch.device | None = None,
    ckpt_dir: Path | None = None,
) -> list[dict[str, object]]:
    """Predict self-assembly probability P(SA), relative apparent `k_cat/K_M` vs. `IIQ`, and Rule 1/2 flags.

    Uses the 3-seed canonical assembly checkpoints for P(SA) (`assembly_prob_sd` is across
    3 seeds) and the 3-seed × 5-fold canonical MTL checkpoints (15 models averaged) for the
    predicted dimensionless relative apparent `k_cat/K_M` vs. `IIQ` (via `expm1` of
    `log1p(relative k_cat/K_M)` clamped at `0.0`; non-detected training sequences are encoded
    as `0.0`). `catalytic_score_sd` reflects dispersion across 15 correlated LORO checkpoints,
    not independent replicate uncertainty.
    """
    if not sequences:
        return []
    dev = device or torch.device("cpu")
    cdir = ckpt_dir or CHECKPOINTS_DIR
    x, mask = encode_sequences(sequences)
    tx = torch.from_numpy(x).to(dev)
    tm = torch.from_numpy(mask).to(dev)

    # 1. Assembly probability P(SA) averaged over the 3 pretrained seeds
    sa_probs = np.zeros((len(SEEDS), len(sequences)), dtype=np.float64)
    for si, seed in enumerate(SEEDS):
        ckpt = load_state_dict_safe(cdir / f"canonical_seed{seed}_assembly.pt")
        enc = SequenceEncoder().to(dev)
        head = nn.Linear(HIDDEN_DIM, 1).to(dev)
        enc.load_state_dict(ckpt["encoder"])
        head.load_state_dict(ckpt["assembly_head"])
        enc.eval()
        head.eval()
        with torch.no_grad():
            sa_probs[si] = torch.sigmoid(head(enc(tx, tm)).squeeze(-1)).cpu().numpy()

    # 2. Catalytic score averaged over the 3 seeds x 5 LORO folds (15 checkpoints)
    cat_preds = []
    for seed in SEEDS:
        for fold in range(1, N_FOLDS + 1):
            model = SequencePredictor(SequenceEncoder()).to(dev)
            model.load_state_dict(load_state_dict_safe(cdir / f"canonical_seed{seed}_fold{fold}.pt"))
            model.eval()
            with torch.no_grad():
                cat_preds.append(torch.expm1(model(tx, tm)).clamp_min(0.0).cpu().numpy())
    cat_arr = np.vstack(cat_preds)

    sa_mean = sa_probs.mean(axis=0)
    sa_sd = sa_probs.std(axis=0, ddof=1) if len(SEEDS) > 1 else np.zeros_like(sa_mean)
    cat_mean = cat_arr.mean(axis=0)
    cat_sd = cat_arr.std(axis=0, ddof=1)

    results: list[dict[str, object]] = []
    for i, raw in enumerate(sequences):
        seq = raw.strip().upper()
        rule_info = annotate_sequence_rules(seq)
        results.append({
            "sequence": seq,
            "assembly_prob_mean": round(float(sa_mean[i]), 4),
            "assembly_prob_sd": round(float(sa_sd[i]), 4),
            "catalytic_score_mean": round(float(cat_mean[i]), 4),
            "catalytic_score_sd": round(float(cat_sd[i]), 4),
            **rule_info,
        })
    return results
