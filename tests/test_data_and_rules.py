"""Unit tests for literature prompts, 100-paper benchmark, Spy-PU audit, and design rules."""

from __future__ import annotations

import pytest

from sapiens.agent_engine import annotate_sequence_rules, summarize_rule_validation
from sapiens.data_engine import (
    audit_spy_pu_dataset,
    build_extraction_prompt,
    load_prompt_config,
    summarize_benchmark,
)


def test_prompt_loading_and_rendering() -> None:
    cfg = load_prompt_config()
    assert isinstance(cfg, dict) and len(cfg) >= 1
    rendered = build_extraction_prompt("Sample peptide IHIHIQI forms beta-sheet fibrils.")
    assert "IHIHIQI" in rendered
    with pytest.raises(KeyError):
        build_extraction_prompt("text", prompt_key="does_not_exist")


def test_benchmark_summary_vote9_and_clusters() -> None:
    bench = summarize_benchmark(vote_threshold=9)
    assert bench["clusters_covered"] == 12
    assert bench["clusters_total"] == 12
    assert abs(bench["vote9_bootstrap_yes_only"]["precision"] - 0.8931) < 0.01
    assert bench["corpus_size"] > 5000

    with pytest.raises(ValueError):
        summarize_benchmark(vote_threshold=999)


def test_spy_pu_dataset_audit() -> None:
    pu = audit_spy_pu_dataset()
    assert pu["assembly_total"] == 29_663
    assert pu["catalytic_total"] == 66
    assert pu["catalytic_active"] == 31
    assert pu["loro_rounds"] == [1, 2, 3, 4, 5]
    assert pu["stress_canonical_aupr"] > pu["stress_shuffled_aupr"]


def test_rule_annotations_and_experimental_validation() -> None:
    n20 = annotate_sequence_rules("IHVHLYI")
    assert n20["rule1_p7_ile"] is True
    assert n20["rule2_in_corridor"] is True
    assert n20["both_rules"] is True

    # Non-heptapeptide inputs return None flags cleanly rather than crashing.
    short = annotate_sequence_rules("IHI")
    assert short["rule1_p7_ile"] is None

    # P7 L substitution breaks Rule 1 while keeping the same molecular weight.
    mutant = annotate_sequence_rules("IHVHLYL")
    assert mutant["rule1_p7_ile"] is False
    assert mutant["rule2_hxh_motif"] is True
    assert mutant["both_rules"] is False

    # Non-H-X-H register fails Rule 2 even if flanking volume is in [640, 700] A^3.
    no_hxh = annotate_sequence_rules("IAVALYI")
    assert no_hxh["rule2_hxh_motif"] is False
    assert no_hxh["rule2_in_corridor"] is False

    # Unknown residue letter raises a clear ValueError rather than KeyError.
    with pytest.raises(ValueError, match="Unsupported amino acid"):
        annotate_sequence_rules("IHVHLXI")

    stats = summarize_rule_validation()
    assert stats["rule1_group_o"]["n_pairs"] == 7
    assert stats["rule1_group_o"]["n_dropped"] == 7
    assert stats["rule2_p7i_matched"]["<640"]["parents_dropped"] == 11
    assert stats["rule2_p7i_matched"][">700"]["parents_dropped"] == 10
    assert abs(stats["rule2_p7i_matched"]["<640"]["paired_wilcoxon_p_two_sided"] - 0.000977) < 1e-4
    assert abs(stats["rule2_p7i_matched"][">700"]["paired_wilcoxon_p_two_sided"] - 0.009277) < 1e-4

    # Verify Harpaz/Tsai (1994) volumes match library_153_heptapeptides_curated.csv exactly.
    import pandas as pd
    from sapiens.paths import CATALYSIS_DIR

    f6 = annotate_sequence_rules("NHVHFII")
    assert f6["v_flank_A3"] == 649.1
    assert f6["both_rules"] is True
    lib = pd.read_csv(CATALYSIS_DIR / "library_153_heptapeptides_curated.csv")
    diffs = [
        abs(annotate_sequence_rules(seq)["v_flank_A3"] - float(v))
        for seq, v in zip(lib["sequence"], lib["v_flank_A3"])
        if len(str(seq)) == 7 and pd.notna(v)
    ]
    assert max(diffs) < 0.11
