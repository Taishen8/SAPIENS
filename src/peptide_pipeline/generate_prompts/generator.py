from __future__ import annotations

import json
from pathlib import Path


SYSTEM_PROMPT = """You are an expert in peptide chemistry. Extract peptide sequences and their self-assembly properties from the provided paper.

Output a markdown table with columns:
| Peptide Sequence | N-term Modification | C-term Modification | Self-Assembly |

Rules:
- Peptide Sequence: Use standard single-letter amino acid codes (ACDEFGHIKLMNPQRSTVWY)
- N-term/C-term Modification: Write "None" if no modification
- Self-Assembly: Write "YES" or "NO"
- Skip cyclic peptides
- Skip sequences longer than 30 amino acids"""


def generate_prompts(
    markdown_dir: str | Path,
    output_path: str | Path,
    model: str = "gpt-4o",
    system_prompt: str | None = None,
) -> Path:
    markdown_dir = Path(markdown_dir)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if system_prompt is None:
        system_prompt = SYSTEM_PROMPT

    requests = []
    for md_file in sorted(markdown_dir.glob("*.md")):
        paper_name = md_file.stem
        content = md_file.read_text(encoding="utf-8", errors="replace")

        request = {
            "custom_id": paper_name,
            "method": "POST",
            "url": "/v1/chat/completions",
            "body": {
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": content},
                ],
            },
        }
        requests.append(request)

    with open(output_path, "w", encoding="utf-8") as f:
        for req in requests:
            f.write(json.dumps(req) + "\n")

    return output_path
