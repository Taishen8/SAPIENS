"""Cross-platform PyTorch device selection with safe Apple Silicon MPS fallback.

On Apple Silicon Macs (M1–M4), `torch.backends.mps` accelerates most tensor ops,
but some PyTorch/macOS builds raise NotImplementedError or produce numerically
divergent outputs on masked Transformer attention (`src_key_padding_mask`). This
helper probes a tiny deterministic 2-layer masked Transformer forward pass against
CPU and falls back to CPU automatically if needed.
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
    """Verify MPS executes a masked 2-layer TransformerEncoder with CPU parity."""
    try:
        dev = torch.device("mps")
        g = torch.Generator().manual_seed(0)
        cpu_layer = torch.nn.TransformerEncoderLayer(
            d_model=20,
            nhead=2,
            dim_feedforward=40,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        cpu_enc = torch.nn.TransformerEncoder(
            cpu_layer, num_layers=2, enable_nested_tensor=False
        ).eval()

        mps_layer = torch.nn.TransformerEncoderLayer(
            d_model=20,
            nhead=2,
            dim_feedforward=40,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        mps_enc = torch.nn.TransformerEncoder(
            mps_layer, num_layers=2, enable_nested_tensor=False
        ).eval()
        mps_enc.load_state_dict({k: v.clone() for k, v in cpu_enc.state_dict().items()})
        mps_enc = mps_enc.to(dev)

        x_cpu = torch.randn(4, 30, 20, generator=g)
        valid_lens = (5, 7, 7, 10)
        pad_cpu = torch.ones(4, 30, dtype=torch.bool)
        for row, length in enumerate(valid_lens):
            pad_cpu[row, :length] = False

        with torch.no_grad():
            out_cpu = cpu_enc(x_cpu, src_key_padding_mask=pad_cpu)
            out_mps = mps_enc(x_cpu.to(dev), src_key_padding_mask=pad_cpu.to(dev)).cpu()

        if not bool(torch.isfinite(out_mps).all().item()):
            return False, "non-finite MPS output"
        max_diff = float((out_mps - out_cpu).abs().max().item())
        if not torch.allclose(out_mps, out_cpu, atol=1e-3, rtol=1e-3):
            return False, f"CPU/MPS mismatch (max_diff={max_diff:.3e})"
        return True, None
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
