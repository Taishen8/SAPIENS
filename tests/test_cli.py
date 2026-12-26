"""Smoke tests for the unified `sapiens` / `python -m sapiens` CLI."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

from sapiens.cli import main as cli_main


def test_cli_rules_outputs_valid_json(capsys: pytest.CaptureFixture[str]) -> None:
    cli_main(["rules"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["rule1_group_o"]["n_dropped"] == 7
    assert payload["rule2_p7i_matched"]["<640"]["parents_dropped"] == 11
    assert payload["rule2_p7i_matched"][">700"]["parents_dropped"] == 10


def test_python_module_help_runs() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "sapiens", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "benchmark" in proc.stdout
    assert "agent-replay" in proc.stdout
    assert "fit-kinetics" in proc.stdout


def test_cli_spectroscopy_and_error_exit(capsys: pytest.CaptureFixture[str]) -> None:
    cli_main(["spectroscopy"])
    spec = json.loads(capsys.readouterr().out)
    assert spec["ftir_blue_shifted"] == 10

    with pytest.raises(SystemExit) as exc:
        cli_main(["benchmark", "--vote-threshold", "999"])
    assert exc.value.code == 1
