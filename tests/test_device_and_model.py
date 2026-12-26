"""Unit tests for device resolution, encoder shapes, checkpoints, and training sanity."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from sapiens.device import describe_environment, resolve_device
from sapiens.model_engine import (
    HIDDEN_DIM,
    MAX_SEQ_LENGTH,
    SequenceEncoder,
    SequencePredictor,
    encode_sequences,
    evaluate_bundled_models,
    quick_training_sanity_check,
    score_sequences,
)


def test_resolve_device_cpu_and_invalid() -> None:
    dev = resolve_device("cpu")
    assert dev.type == "cpu"
    env = describe_environment(dev)
    assert env["active_device"] == "cpu"
    assert "torch" in env
    with pytest.raises(ValueError):
        resolve_device("tpu")


def test_sequence_encoder_forward_and_length_guard() -> None:
    enc = SequenceEncoder(hidden=HIDDEN_DIM, max_length=MAX_SEQ_LENGTH)
    x = torch.randn(4, 7, 5)
    mask = torch.tensor(
        [
            [True, True, True, True, True, True, True],
            [True, True, True, True, True, False, False],
            [True, True, True, True, False, False, False],
            [True, True, True, False, False, False, False],
        ]
    )
    out = enc(x, mask)
    assert out.shape == (4, HIDDEN_DIM)
    assert torch.isfinite(out).all()

    pred = SequencePredictor(enc)(x, mask)
    assert pred.shape == (4,)

    too_long = torch.randn(1, MAX_SEQ_LENGTH + 1, 5)
    too_long_mask = torch.ones(1, MAX_SEQ_LENGTH + 1, dtype=torch.bool)
    with pytest.raises(ValueError):
        enc(too_long, too_long_mask)


def test_encode_sequences_validation() -> None:
    x, mask = encode_sequences(["IHVHLYI", "IHIHIQI"])
    assert x.shape == (2, MAX_SEQ_LENGTH, 5)
    assert mask.shape == (2, MAX_SEQ_LENGTH)
    assert int(mask[0].sum()) == 7
    assert np.isfinite(x).all()

    with pytest.raises(ValueError):
        encode_sequences([""])
    with pytest.raises(ValueError):
        encode_sequences(["IHIHIQX"])
    with pytest.raises(ValueError):
        encode_sequences(["A" * (MAX_SEQ_LENGTH + 1)])


def test_bundled_checkpoints_reproduce_canonical_vs_baseline() -> None:
    ev = evaluate_bundled_models(
        conditions=("canonical", "catalytic_only", "published368_steps"),
        device=torch.device("cpu"),
    )
    assert "published368_steps" in ev["loro_models"]
    assert ev["n_catalytic"] == 66
    assert ev["n_active"] == 31
    assert abs(ev["class_prevalence"] - 31 / 66) < 1e-6

    canon = ev["loro_models"]["canonical"]
    cat_only = ev["loro_models"]["catalytic_only"]
    assert abs(canon["heldout_pooled_auroc"] - 0.8645) < 0.005
    assert abs(cat_only["heldout_pooled_auroc"] - 0.6820) < 0.005
    assert canon["heldout_pooled_auroc"] > cat_only["heldout_pooled_auroc"]
    assert np.isfinite(canon["train_fold_auroc_mean"])
    assert np.isfinite(canon["train_fold_auroc_sd"])


def test_score_sequences_and_one_epoch_train() -> None:
    assert score_sequences([], device=torch.device("cpu")) == []
    preds = score_sequences(["IHVHLYI", "NHVHFII", "IHIHIQI"], device=torch.device("cpu"))
    assert len(preds) == 3
    for row in preds:
        assert 0.0 <= row["assembly_prob_mean"] <= 1.0
        assert row["catalytic_score_mean"] >= 0.0
        assert row["rule1_p7_ile"] is True

    chk = quick_training_sanity_check(device=torch.device("cpu"), n_samples=256)
    assert chk["finite"] == 1.0
    assert chk["zero_loss"] > 0.0
    assert chk["epoch1_loss"] > 0.0
