"""Validate Stage 2/3 selection-agent JSON outputs against the frozen schema and invariants."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jsonschema
import pandas as pd

from sapiens.paths import AGENT_CACHE_DIR

DEFAULT_SCHEMA_PATH = AGENT_CACHE_DIR / "agent_output.schema.json"
DEFAULT_REF_PATH = AGENT_CACHE_DIR / "internal_reference_66.csv"
EXPECTED_SELECTION_SIZE: dict[int, int] = {1: 40, 2: 30}


def validate_agent_output_dict(
    output: dict[str, Any],
    schema_path: Path = DEFAULT_SCHEMA_PATH,
    reference_csv: Path = DEFAULT_REF_PATH,
) -> dict[str, Any]:
    """Validate an agent decision payload against JSON Schema and scientific constraints.

    Checks:
      1. Full JSON Schema conformance (`agent_output.schema.json`).
      2. Exact candidate count (`40` for Pass 1, `30` for Pass 2).
      3. Contiguous 1-based ranking with zero duplicate IDs or sequences.
      4. Closed-evidence runs cite zero external sources; all internal reference IDs exist.
    """
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    jsonschema.validate(output, schema)

    pass_num = int(output["pass"])
    if pass_num not in EXPECTED_SELECTION_SIZE:
        raise ValueError(f"Unsupported pass number {pass_num}; expected one of {sorted(EXPECTED_SELECTION_SIZE)}.")
    condition = str(output["condition"])
    expected_size = EXPECTED_SELECTION_SIZE[pass_num]
    selection = output["selection"]

    if len(selection) != expected_size:
        raise ValueError(f"Expected {expected_size} selected candidates for pass {pass_num}, got {len(selection)}.")

    ranks = [int(row["rank"]) for row in selection]
    if ranks != list(range(1, expected_size + 1)):
        raise ValueError("Selection ranks must be contiguous and sorted starting at 1.")

    cand_ids = [row["candidate_id"] for row in selection]
    seqs = [row["sequence"] for row in selection]
    if len(set(cand_ids)) != expected_size:
        raise ValueError("Selection contains duplicate candidate IDs.")
    if len(set(seqs)) != expected_size:
        raise ValueError("Selection contains duplicate sequences.")

    ref_ids = set(pd.read_csv(reference_csv)["reference_id"])
    ext_sources = output.get("external_sources", [])
    source_ids = {s["source_id"] for s in ext_sources}
    if len(source_ids) != len(ext_sources):
        raise ValueError("External source IDs must be unique.")
    if condition == "closed" and ext_sources:
        raise ValueError("Closed-evidence output cannot contain external sources.")

    for row in selection:
        if not set(row["internal_reference_ids"]) <= ref_ids:
            raise ValueError(f"Unknown internal reference ID cited by {row['candidate_id']}.")
        if not set(row["external_source_ids"]) <= source_ids:
            raise ValueError(f"Unknown external source ID cited by {row['candidate_id']}.")
        if condition == "closed" and row["external_source_ids"]:
            raise ValueError("Closed-evidence candidate cannot cite external sources.")
        # `closest_alternative_candidate_id` may reference any ID in the candidate universe, not just top-N.
        alt = row.get("closest_alternative_candidate_id")
        if alt == row["candidate_id"]:
            raise ValueError(f"Candidate {row['candidate_id']} cannot be its own closest alternative.")

    return {
        "valid": True,
        "condition": condition,
        "pass": pass_num,
        "replicate": int(output["replicate"]),
        "n_selected": expected_size,
        "n_external_sources": len(ext_sources),
    }
