"""Load and render the exact DeepSeek-R1 literature-extraction prompts (`prompts.yaml`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from sapiens.paths import PROMPTS_DIR

DEFAULT_PROMPTS_PATH = PROMPTS_DIR / "prompts.yaml"


def load_prompt_config(path: Path = DEFAULT_PROMPTS_PATH) -> dict[str, Any]:
    """Load the YAML prompt specification used for literature extraction."""
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in prompt config: {path}")
    return data


def build_extraction_prompt(
    paper_text: str,
    prompt_key: str | None = None,
    path: Path = DEFAULT_PROMPTS_PATH,
) -> str:
    """Format a paper excerpt into a literature-extraction prompt string.

    Uses `prompt_key` when specified, otherwise selects the first top-level key found in
    `prompts.yaml`. Non-string YAML sections are serialized with `yaml.safe_dump`. Always
    works offline without any LLM SDK.
    """
    cfg = load_prompt_config(path)
    if prompt_key is not None:
        if prompt_key not in cfg:
            raise KeyError(f"Prompt key '{prompt_key}' not in {list(cfg.keys())}")
        template = cfg[prompt_key]
    else:
        first_key = next(iter(cfg.keys()))
        template = cfg[first_key]

    text_block = template if isinstance(template, str) else yaml.safe_dump(template, sort_keys=False)
    return f"{text_block.rstrip()}\n\n---\nPaper Text:\n{paper_text.strip()}\n"
