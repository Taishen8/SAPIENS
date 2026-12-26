"""Deterministic offline replay and aggregation of bundled Stage 2/3 agent outputs.

Allows full verification of schema compliance, candidate diversity, and consensus
ranking with zero API keys or network access.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from sapiens.agent_engine.validator import validate_agent_output_dict
from sapiens.paths import AGENT_CACHE_DIR


def replay_cached_agent_outputs(
    cache_dir: Path | None = None,
    pass_number: int = 1,
    top_k: int = 10,
) -> dict[str, Any]:
    """Validate and aggregate all bundled cached agent runs for `pass_number` (1 or 2)."""
    if pass_number not in (1, 2):
        raise ValueError(f"pass_number must be 1 or 2, got {pass_number}.")
    base = cache_dir or AGENT_CACHE_DIR
    sub = base / f"outputs_pass{pass_number}"
    files = sorted(sub.glob("*.json"))
    if not files:
        raise FileNotFoundError(f"No cached agent JSON outputs found in {sub}.")

    validations = []
    seq_votes: Counter[str] = Counter()
    closed_votes: Counter[str] = Counter()
    retrieval_votes: Counter[str] = Counter()

    schema_path = base / "agent_output.schema.json"
    ref_csv = base / "internal_reference_66.csv"
    if not schema_path.exists():
        schema_path = AGENT_CACHE_DIR / "agent_output.schema.json"
    if not ref_csv.exists():
        ref_csv = AGENT_CACHE_DIR / "internal_reference_66.csv"

    for path in files:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            info = validate_agent_output_dict(
                payload, schema_path=schema_path, reference_csv=ref_csv
            )
        except Exception as exc:
            raise ValueError(f"Failed validating {path.name}: {exc}") from exc
        validations.append({"file": path.name, **info})
        for row in payload["selection"]:
            seq = row["sequence"]
            seq_votes[seq] += 1
            if info["condition"] == "closed":
                closed_votes[seq] += 1
            elif info["condition"] == "retrieval":
                retrieval_votes[seq] += 1
            else:
                raise ValueError(f"Unexpected condition '{info['condition']}' in {path.name}.")

    # Summarize how often top candidates agree across independent agent replicates
    top_consensus = [
        {
            "sequence": seq,
            "total_votes": cnt,
            "closed_votes": closed_votes[seq],
            "retrieval_votes": retrieval_votes[seq],
        }
        for seq, cnt in seq_votes.most_common(top_k)
    ]

    return {
        "pass": pass_number,
        "n_runs_validated": len(validations),
        "all_valid": all(v["valid"] for v in validations),
        "unique_sequences_selected": len(seq_votes),
        "top_consensus": top_consensus,
        "runs": validations,
    }
