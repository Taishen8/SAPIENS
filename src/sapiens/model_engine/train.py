"""Deterministic assembly pretraining and fixed-normalized multi-task LORO adaptation."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from sapiens.model_engine.architecture import (
    ASSEMBLY_EPOCHS,
    HIDDEN_DIM,
    SequenceEncoder,
    SequencePredictor,
    copy_state_cpu,
)


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ReplayStream:
    """Cycles reproducibly through shuffled assembly indices during catalytic adaptation.

    Replaying assembly examples prevents catastrophic forgetting of the structural
    representation while fine-tuning on the much smaller catalytic dataset (`n = 66`).
    """

    def __init__(self, size: int, seed: int) -> None:
        self.size = int(size)
        self.rng = np.random.default_rng(seed)
        self.order = np.empty(0, dtype=int)
        self.pos = 0

    def draw(self, count: int) -> np.ndarray:
        chunks = []
        remaining = int(count)
        while remaining > 0:
            if self.pos >= len(self.order):
                self.order = self.rng.permutation(self.size)
                self.pos = 0
            take = min(remaining, len(self.order) - self.pos)
            chunks.append(self.order[self.pos : self.pos + take])
            self.pos += take
            remaining -= take
        return np.concatenate(chunks)


def predict_assembly_probability(
    encoder: SequenceEncoder,
    head: nn.Linear,
    x: np.ndarray,
    mask: np.ndarray,
    device: torch.device,
    batch_size: int = 512,
) -> np.ndarray:
    """Predict calibrated sigmoid self-assembly probabilities P(SA) in `[0, 1]`."""
    encoder.eval()
    head.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            stop = min(start + batch_size, len(x))
            bx = torch.from_numpy(x[start:stop]).to(device)
            bm = torch.from_numpy(mask[start:stop]).to(device)
            logits = head(encoder(bx, bm)).squeeze(-1)
            outputs.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(outputs).astype(np.float32)


def train_assembly(
    train_x: np.ndarray,
    train_mask: np.ndarray,
    train_y: np.ndarray,
    seed: int,
    device: torch.device,
    epochs: int = ASSEMBLY_EPOCHS,
    batch_size: int = 256,
) -> tuple[SequenceEncoder, nn.Linear, float, float]:
    """Pretrain the shared `SequenceEncoder` on binary self-assembly labels (BCE with `pos_weight`)."""
    seed_everything(seed)
    encoder = SequenceEncoder().to(device)
    head = nn.Linear(HIDDEN_DIM, 1).to(device)
    params = list(encoder.parameters()) + list(head.parameters())
    optimizer = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)

    tx = torch.from_numpy(train_x)
    tm = torch.from_numpy(train_mask)
    ty = torch.from_numpy(train_y.astype(np.float32))
    pos = float(ty.sum())
    neg = float(len(ty) - pos)
    if pos == 0.0 or neg == 0.0:
        raise ValueError("Assembly training labels must contain both positive and negative examples.")
    pos_weight = torch.tensor(neg / pos, dtype=torch.float32, device=device)

    # Zero-logit baseline loss used later to balance multi-task loss magnitudes
    zero_loss = float(
        nn.functional.binary_cross_entropy_with_logits(
            torch.zeros(len(ty), device=device), ty.to(device), pos_weight=pos_weight
        ).item()
    )

    loader = DataLoader(
        TensorDataset(tx, tm, ty),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        num_workers=0,
    )
    last_loss = float("nan")
    for epoch in range(1, epochs + 1):
        # Short linear warmup over the first 2 epochs stabilizes Transformer gradients
        for group in optimizer.param_groups:
            group["lr"] = 1e-3 * min(1.0, epoch / 2.0)
        encoder.train()
        head.train()
        losses = []
        for bx, bm, by in loader:
            bx, bm, by = bx.to(device), bm.to(device), by.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = head(encoder(bx, bm)).squeeze(-1)
            loss = nn.functional.binary_cross_entropy_with_logits(
                logits, by, pos_weight=pos_weight
            )
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite assembly pretraining loss encountered.")
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        last_loss = float(np.mean(losses))
    return encoder, head, zero_loss, last_loss


def adapt_fixed_normalized(
    pretrained_encoder: dict[str, torch.Tensor],
    pretrained_head: dict[str, torch.Tensor],
    assembly_train_x: np.ndarray,
    assembly_train_mask: np.ndarray,
    assembly_train_y: np.ndarray,
    catalytic_train_x: np.ndarray,
    catalytic_train_mask: np.ndarray,
    catalytic_train_y: np.ndarray,
    catalytic_eval_x: np.ndarray,
    catalytic_eval_mask: np.ndarray,
    learning_rate: float,
    cycles: int,
    seed: int,
    device: torch.device,
) -> tuple[np.ndarray, dict[str, torch.Tensor]]:
    """Fine-tune a pretrained assembly encoder on `log1p(relative apparent k_cat/K_M vs. IIQ)` with assembly replay.

    Non-detected training sequences are encoded as `0.0` (dimensionless relative scale vs. `IIQ`).
    Each task loss is divided by its constant zero-prediction baseline loss before
    averaging 50/50 so neither task dominates optimization due to unit scale.
    """
    assembly_head = nn.Linear(HIDDEN_DIM, 1).to(device)
    assembly_head.load_state_dict(pretrained_head)
    seed_everything(seed)
    encoder = SequenceEncoder().to(device)
    encoder.load_state_dict(pretrained_encoder)
    model = SequencePredictor(encoder).to(device)
    params = list(model.parameters()) + list(assembly_head.parameters())
    optimizer = torch.optim.AdamW(params, lr=learning_rate, weight_decay=1e-4)

    cx = torch.from_numpy(catalytic_train_x).to(device)
    cm = torch.from_numpy(catalytic_train_mask).to(device)
    log_y = torch.log1p(torch.from_numpy(catalytic_train_y.astype(np.float32)).to(device))
    # Zero-prediction baseline losses rescale both tasks to O(1) before 50/50 averaging.
    # Default smooth_l1_loss uses beta=1.0 on log1p(relative apparent k_cat/K_M vs. IIQ).
    cat_zero = float(nn.functional.smooth_l1_loss(torch.zeros_like(log_y), log_y).item())
    if cat_zero == 0.0:
        raise ValueError("Catalytic training labels are identically zero; cannot normalize loss.")

    ay_t = torch.from_numpy(assembly_train_y.astype(np.float32))
    pos = float(ay_t.sum())
    neg = float(len(ay_t) - pos)
    if pos == 0.0 or neg == 0.0:
        raise ValueError("Assembly replay labels must contain both positive and negative examples.")
    pos_weight = torch.tensor(neg / pos, dtype=torch.float32, device=device)
    asm_zero = float(
        nn.functional.binary_cross_entropy_with_logits(
            torch.zeros(len(ay_t), device=device), ay_t.to(device), pos_weight=pos_weight
        ).item()
    )
    # Fixed offset decouples the assembly replay permutation RNG from model weight initialization.
    replay = ReplayStream(len(assembly_train_y), seed=seed * 1000 + 105)

    for cycle in range(1, cycles + 1):
        for group in optimizer.param_groups:
            group["lr"] = learning_rate * min(1.0, cycle / 10.0)
        model.train()
        assembly_head.train()
        perm = torch.randperm(len(log_y), device=device)
        for batch in perm.split(32):
            optimizer.zero_grad(set_to_none=True)
            cat_loss = nn.functional.smooth_l1_loss(
                model(cx[batch], cm[batch]), log_y[batch]
            )
            ridx = replay.draw(len(batch))
            rx = torch.from_numpy(assembly_train_x[ridx]).to(device)
            rm = torch.from_numpy(assembly_train_mask[ridx]).to(device)
            ry = torch.from_numpy(assembly_train_y[ridx].astype(np.float32)).to(device)
            asm_logits = assembly_head(model.encoder(rx, rm)).squeeze(-1)
            asm_loss = nn.functional.binary_cross_entropy_with_logits(
                asm_logits, ry, pos_weight=pos_weight
            )
            loss = 0.5 * (cat_loss / cat_zero + asm_loss / asm_zero)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite multi-task adaptation loss encountered.")
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()

    model.eval()
    preds = []
    with torch.no_grad():
        ex = torch.from_numpy(catalytic_eval_x).to(device)
        em = torch.from_numpy(catalytic_eval_mask).to(device)
        for batch in torch.arange(len(ex), device=device).split(512):
            p = torch.expm1(model(ex[batch], em[batch])).clamp_min(0.0)
            preds.append(p.cpu().numpy())
    return np.concatenate(preds).astype(np.float32), copy_state_cpu(model)


def quick_training_sanity_check(
    npz_path: Path | str | None = None,
    device: torch.device | None = None,
    n_samples: int = 512,
) -> dict[str, float]:
    """Run a fast 1-epoch assembly pretraining check on a small slice to confirm CPU/MPS/CUDA training works."""
    from sapiens.paths import ASSEMBLY_PU_DIR

    dev = device or torch.device("cpu")
    with np.load(npz_path or (ASSEMBLY_PU_DIR / "training_inputs.npz"), allow_pickle=False) as data:
        x = data["canonical_assembly_x"][:n_samples]
        m = data["canonical_assembly_mask"][:n_samples]
        y = data["canonical_assembly_y"][:n_samples]
    _enc, _head, zero_loss, final_loss = train_assembly(
        x, m, y, seed=11, device=dev, epochs=1, batch_size=128
    )
    return {
        "n_samples": float(n_samples),
        "zero_loss": zero_loss,
        "epoch1_loss": final_loss,
        "finite": 1.0 if np.isfinite(final_loss) else 0.0,
    }
