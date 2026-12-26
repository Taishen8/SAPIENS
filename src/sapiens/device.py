"""Cross-platform PyTorch device selection with safe Apple Silicon MPS fallback.

On Apple Silicon Macs (M1–M4), `torch.backends.mps` accelerates most tensor ops,
but older PyTorch builds occasionally raise NotImplementedError on masked
Transformer attention (`src_key_padding_mask`). This helper probes a tiny
masked forward pass and falls back to CPU automatically if needed.
"""

from __future__ import annotations

import platform
import re
import sys

import torch


def resolve_device(requested: str = "auto") -> torch.device:
    """Resolve a user device string ('auto', 'cpu', 'mps', 'cuda', or 'cuda:0').

    When `requested == "auto"`, prefers CUDA, then Apple Silicon MPS (verified
    via a quick masked attention probe), then CPU.
    """
    req = requested.strip().lower()
    if req == "cpu":
        return torch.device("cpu")

    if req.startswith("cuda"):
        if not re.fullmatch(r"cuda(:\d+)?", req):
            raise ValueError(f"Unknown device '{requested}'. Use auto, cpu, mps, cuda, or cuda:N.")
        if not torch.cuda.is_available():
            raise RuntimeError(f"Requested device '{requested}', but CUDA is not available.")
        return torch.device(req)

    if req == "mps":
        if not _mps_available():
            raise RuntimeError("Requested device 'mps', but Apple Silicon MPS is not available.")
        ok, err = _probe_mps_masked_transformer()
        if not ok:
            print(
                f"[device] MPS masked Transformer probe failed ({err}); falling back to CPU.",
                file=sys.stderr,
            )
            return torch.device("cpu")
        return torch.device("mps")

    if req != "auto":
        raise ValueError(f"Unknown device '{requested}'. Use auto, cpu, mps, cuda, or cuda:N.")

    if torch.cuda.is_available():
        return torch.device("cuda")
    if _mps_available():
        ok, err = _probe_mps_masked_transformer()
        if ok:
            return torch.device("mps")
        print(
            f"[device] MPS masked Transformer probe failed ({err}); falling back to CPU.",
            file=sys.stderr,
        )
    return torch.device("cpu")


def _mps_available() -> bool:
    return bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())


def _probe_mps_masked_transformer() -> tuple[bool, str | None]:
    """Test whether TransformerEncoder + src_key_padding_mask executes cleanly on MPS."""
    try:
        dev = torch.device("mps")
        layer = torch.nn.TransformerEncoderLayer(
            d_model=8, nhead=2, dim_feedforward=16, batch_first=True, norm_first=True
        ).to(dev)
        x = torch.zeros(2, 4, 8, device=dev)
        mask = torch.tensor(
            [[False, False, True, True], [False, False, False, True]], device=dev
        )
        with torch.no_grad():
            out = layer(x, src_key_padding_mask=mask)
        if bool(torch.isfinite(out).all().item()):
            return True, None
        return False, "non-finite output"
    except Exception as exc:
        return False, str(exc)


def describe_environment(device: torch.device | None = None) -> dict[str, str]:
    """Return a clean summary dictionary of OS, Python, PyTorch, and compute device."""
    info = {
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": str(torch.cuda.is_available()),
        "mps_available": str(_mps_available()),
    }
    if device is not None:
        info["active_device"] = str(device)
    return info
