from __future__ import annotations

from pathlib import Path


def extract_papers_stub(
    pdf_dir: str | Path,
    output_dir: str | Path,
) -> None:
    raise NotImplementedError(
        "PDF extraction is a manual step. Use marker or similar tools:\n"
        "  marker_single <pdf_file> <output_dir>\n"
        "  marker <pdf_dir> <output_dir>\n\n"
        "Expected output: One markdown file per PDF in output_dir."
    )
