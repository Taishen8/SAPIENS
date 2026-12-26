"""Stage 2 — Model Engine: compact Transformer encoder, training, evaluation, and inference."""

from sapiens.model_engine.architecture import (
    ASSEMBLY_EPOCHS,
    HIDDEN_DIM,
    MAX_SEQ_LENGTH,
    SEEDS,
    SequenceEncoder,
    SequencePredictor,
    load_state_dict_safe,
)
from sapiens.model_engine.evaluate import evaluate_bundled_models, evaluate_frozen_probe
from sapiens.model_engine.features import encode_sequences, load_sp5_table
from sapiens.model_engine.predict import score_sequences
from sapiens.model_engine.train import (
    adapt_fixed_normalized,
    quick_training_sanity_check,
    train_assembly,
)

__all__ = [
    "SEEDS",
    "HIDDEN_DIM",
    "MAX_SEQ_LENGTH",
    "ASSEMBLY_EPOCHS",
    "SequenceEncoder",
    "SequencePredictor",
    "load_state_dict_safe",
    "load_sp5_table",
    "encode_sequences",
    "train_assembly",
    "adapt_fixed_normalized",
    "quick_training_sanity_check",
    "evaluate_frozen_probe",
    "evaluate_bundled_models",
    "score_sequences",
]
