"""Unit tests for offline agent-output validation, replay, and live-client guard."""

from __future__ import annotations

import copy
import json

import jsonschema
import pytest

from sapiens.agent_engine import (
    replay_cached_agent_outputs,
    run_openai_compatible_prompt,
    validate_agent_output_dict,
)
from sapiens.paths import AGENT_CACHE_DIR


def test_replay_cached_pass1_and_pass2() -> None:
    rep1 = replay_cached_agent_outputs(pass_number=1)
    assert rep1["n_runs_validated"] == 10
    assert rep1["all_valid"] is True
    assert len(rep1["top_consensus"]) == 10

    rep2 = replay_cached_agent_outputs(pass_number=2)
    assert rep2["n_runs_validated"] == 10
    assert rep2["all_valid"] is True


def test_validator_rejects_duplicate_ranks_and_closed_external_sources() -> None:
    sample_path = AGENT_CACHE_DIR / "outputs_pass1" / "closed_01.json"
    base = json.loads(sample_path.read_text(encoding="utf-8"))
    assert validate_agent_output_dict(base)["valid"] is True

    bad_rank = copy.deepcopy(base)
    bad_rank["selection"][1]["rank"] = 1
    with pytest.raises(ValueError):
        validate_agent_output_dict(bad_rank)

    bad_ext = copy.deepcopy(base)
    bad_ext["external_sources"] = [
        {"source_id": "EXT1", "title": "Fake", "url": "https://example.org", "year": 2025}
    ]
    with pytest.raises((ValueError, jsonschema.ValidationError)):
        validate_agent_output_dict(bad_ext)


def test_live_client_errors_cleanly_without_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        run_openai_compatible_prompt("Hello", api_key=None)
