"""Recompute 100-paper LLM benchmark consensus voting and semantic-topic coverage."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from sapiens.paths import BENCHMARK_DIR


def load_vote_sweep(path: Path | None = None) -> pd.DataFrame:
    """Load the DeepSeek-R1 raw-vote consensus sweep (`k = 1..20`) on `groundtruth_100.tsv`.

    Among the 100 benchmark papers, 63 had extractable peptide-level ground-truth records.
    """
    csv_path = path or (BENCHMARK_DIR / "benchmark_threshold_metrics.csv")
    df = pd.read_csv(csv_path)
    sub = df[
        (df["groundtruth_version"] == "groundtruth_100.tsv")
        & (df["policy"] == "raw_vote_count")
    ].copy()
    sub["threshold"] = sub["threshold"].astype(int)
    return sub.sort_values("threshold").reset_index(drop=True)


def load_semantic_coverage(path: Path | None = None) -> pd.DataFrame:
    """Load 12-cluster year-matched semantic-topic coverage comparing 100 benchmark vs. 5,449 corpus papers."""
    csv_path = path or (BENCHMARK_DIR / "semantic_cluster_coverage.csv")
    return pd.read_csv(csv_path).sort_values("corpus_papers", ascending=False).reset_index(drop=True)


def summarize_benchmark(vote_threshold: int = 9) -> dict[str, Any]:
    """Return validation metrics for the 100-paper benchmark at `vote_threshold`.

    Note: `vote9_bootstrap_yes_only` and `vote9_bootstrap_all` are precomputed bootstrap
    confidence intervals specifically for `vote_threshold == 9` (`vote9_bootstrap_ci.json`),
    evaluated against the updated `groundtruth_100_2.tsv` audit table.
    """
    sweep = load_vote_sweep()
    row = sweep[sweep["threshold"] == vote_threshold]
    if row.empty:
        lo, hi = int(sweep["threshold"].min()), int(sweep["threshold"].max())
        raise ValueError(f"Threshold {vote_threshold} not found in vote sweep (valid range: {lo}..{hi}).")
    r = row.iloc[0]

    clusters = load_semantic_coverage()
    vote9_ci = json.loads((BENCHMARK_DIR / "vote9_bootstrap_ci.json").read_text(encoding="utf-8"))
    cov_metrics = json.loads((BENCHMARK_DIR / "text_coverage_metrics.json").read_text(encoding="utf-8"))

    # Count how many clusters contain at least one benchmark paper (12/12 expected)
    n_covered = int((clusters["benchmark_observed"] > 0).sum())
    n_total_clusters = int(len(clusters))
    n_benchmark_papers = int(clusters["benchmark_observed"].sum())

    return {
        "vote_threshold": vote_threshold,
        "sweep_groundtruth_version": "groundtruth_100.tsv",
        "bootstrap_groundtruth_version": "groundtruth_100_2.tsv",
        "selected_records": int(r["selected_records"]),
        "truth_records": int(r["truth_records"]),
        "precision_sweep": float(r["precision"]),
        "recall_sweep": float(r["recall"]),
        "f1_sweep": float(r["f1"]),
        "vote9_bootstrap_yes_only": vote9_ci["yes_only"],
        "vote9_bootstrap_all": vote9_ci["all"],
        "clusters_covered": n_covered,
        "clusters_total": n_total_clusters,
        "benchmark_papers_matched": n_benchmark_papers,
        "corpus_size": int(clusters["corpus_papers"].sum()),
        "coverage_metrics": cov_metrics,
    }
