"""Repository-relative path helpers.

All loaders resolve paths relative to the repository root so commands work
identically on macOS, Linux, and Windows regardless of the caller's working
directory (as long as the package is installed from the repo with `pip install -e .`).
"""

from __future__ import annotations

from pathlib import Path

# src/sapiens/paths.py -> parents[2] is the repository root
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
PROMPTS_DIR = DATA_DIR / "prompts"
BENCHMARK_DIR = DATA_DIR / "benchmark"
ASSEMBLY_PU_DIR = DATA_DIR / "assembly_pu"
CATALYSIS_DIR = DATA_DIR / "catalysis"
AGENT_CACHE_DIR = DATA_DIR / "agent_cache"
CHECKPOINTS_DIR = DATA_DIR / "checkpoints"
