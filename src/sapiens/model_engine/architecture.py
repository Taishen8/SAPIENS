"""Compact 2-layer Transformer encoder and predictor head used in SAPIENS v2.

Why this architecture is intentionally small (`hidden_dim = 20`, 2 heads, 2 layers):
- The downstream catalytic dataset has only `n = 66` standardized internal sequences.
- A compact encoder (7,600 parameters; 7,621 with the scalar head) transfers cleanly
  from the 29,663 Spy-PU self-assembly sequences without overfitting sparse catalytic
  supervision and runs in seconds on standard laptops (CPU or Apple Silicon MPS).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

SEEDS: tuple[int, ...] = (11, 29, 47)
N_FOLDS: int = 5
NUM_DESCRIPTORS: int = 5
HIDDEN_DIM: int = 20
MAX_SEQ_LENGTH: int = 30
ASSEMBLY_EPOCHS: int = 4


def masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Average token embeddings strictly over non-padding residue positions."""
    weights = mask.unsqueeze(-1).to(values.dtype)
    denom = weights.sum(dim=1).clamp_min(1.0)
    return (values * weights).sum(dim=1) / denom


class SequenceEncoder(nn.Module):
    """Pre-norm 2-layer Transformer over 5 physicochemical residue descriptors."""

    def __init__(self, hidden: int = HIDDEN_DIM, max_length: int = MAX_SEQ_LENGTH) -> None:
        super().__init__()
        self.hidden = hidden
        self.max_length = max_length
        self.input = nn.Linear(NUM_DESCRIPTORS, hidden)
        self.position = nn.Parameter(torch.zeros(1, max_length, hidden))
        layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=2,
            dim_feedforward=hidden * 2,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        # Disable nested tensors explicitly because norm_first=True does not use them
        # and omitting this flag emits a noisy UserWarning on every instantiation.
        self.network = nn.TransformerEncoder(
            layer, num_layers=2, enable_nested_tensor=False
        )
        self.normalise = nn.LayerNorm(hidden)
        nn.init.normal_(self.position, std=0.02)

    def forward(self, descriptors: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Encode padded sequences `(B, L, 5)` with valid mask `(B, L)` (`True`=valid) -> `(B, H)`."""
        seq_len = descriptors.shape[1]
        if seq_len > self.max_length:
            raise ValueError(f"Sequence length {seq_len} exceeds max_length={self.max_length}.")
        hidden = self.input(descriptors)
        hidden = self.network(
            hidden + self.position[:, :seq_len],
            # PyTorch expects True at positions to ignore (padding).
            src_key_padding_mask=~mask,
        )
        return self.normalise(masked_mean(hidden, mask))


class SequencePredictor(nn.Module):
    """Shared `SequenceEncoder` paired with a scalar linear prediction head."""

    def __init__(self, encoder: SequenceEncoder) -> None:
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(encoder.hidden, 1)

    def forward(self, descriptors: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Return scalar logits (assembly) or predicted `log1p(relative k_cat/K_M vs. IIQ)` (catalysis)."""
        return self.head(self.encoder(descriptors, mask)).squeeze(-1)


def copy_state_cpu(module: nn.Module) -> dict[str, torch.Tensor]:
    """Return a detached CPU copy of a module's state dict for reproducible snapshotting."""
    return {
        key: value.detach().cpu().clone()
        for key, value in module.state_dict().items()
    }


def load_state_dict_safe(path: Path) -> Any:
    """Load a PyTorch checkpoint onto CPU using `weights_only=True` when supported."""
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")
