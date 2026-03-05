from __future__ import annotations

VALID_AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"


def is_valid_seq(seq: str) -> bool:
    return all(aa in VALID_AMINO_ACIDS for aa in seq)
