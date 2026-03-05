"""Filter likely positive samples using spy threshold from PU learning.

This module implements Stage 7 of the peptide pipeline:
1. Analyze spy predictions to compute threshold
2. Filter unlabeled samples to identify likely positives
3. Create stage2 dataset for final training
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl


# Default cutoff percentile (15th percentile of spy predictions)
DEFAULT_CUTOFF = 0.15


@dataclass
class SpyStats:
    """Statistics from spy analysis."""

    threshold: float
    cutoff: float
    spy_count: int
    spy_mean: float
    spy_std: float
    spy_min: float
    spy_max: float
    positive_count: int
    positive_mean: float
    negative_count: int
    negative_mean: float
    unlabeled_count: int
    unlabeled_mean: float
    unlabeled_below_threshold: int

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "threshold": self.threshold,
            "cutoff": self.cutoff,
            "spy_count": self.spy_count,
            "spy_mean": self.spy_mean,
            "spy_std": self.spy_std,
            "spy_min": self.spy_min,
            "spy_max": self.spy_max,
            "positive_count": self.positive_count,
            "positive_mean": self.positive_mean,
            "negative_count": self.negative_count,
            "negative_mean": self.negative_mean,
            "unlabeled_count": self.unlabeled_count,
            "unlabeled_mean": self.unlabeled_mean,
            "unlabeled_below_threshold": self.unlabeled_below_threshold,
        }


def check_stage1(
    stage1_path: Path | str,
    preds_path: Path | str,
    pred_key: list[str] | None = None,
    cutoff: float = DEFAULT_CUTOFF,
) -> tuple[float, SpyStats, pl.DataFrame]:
    """Analyze spy predictions and compute threshold.

    Args:
        stage1_path: Path to stage1 dataset CSV.
        preds_path: Path to predictions CSV from infer-classifier.
        pred_key: Column name(s) for predictions. If multiple, takes mean.
                  Defaults to ["model_0_sa"].
        cutoff: Percentile cutoff for threshold (default: 0.15 = 15th percentile).

    Returns:
        Tuple of (threshold, spy_stats, analysis_df).
        - threshold: The computed spy threshold value.
        - spy_stats: Statistics about spy and other sample predictions.
        - analysis_df: DataFrame with all samples and their predictions/types.
    """
    if pred_key is None:
        pred_key = ["model_0_sa"]

    stage1_path = Path(stage1_path)
    preds_path = Path(preds_path)

    # Load data
    data = pl.read_csv(stage1_path, comment_prefix="#")
    preds = pl.read_csv(preds_path, comment_prefix="#")

    # Identify sample types by sa/sa_real columns
    # Positive: sa="YES" and sa_real="YES"
    # Negative: sa="NO" and sa_real="NO"
    # Spy: sa="NO" and sa_real="YES" (positive disguised as negative)
    # Unlabeled: sa_real="UNLABELED"
    positive_seqs = data.filter(
        (pl.col("sa") == "YES") & (pl.col("sa_real") == "YES")
    )["seq"].to_list()
    negative_seqs = data.filter(
        (pl.col("sa") == "NO") & (pl.col("sa_real") == "NO")
    )["seq"].to_list()
    spy_seqs = data.filter(
        (pl.col("sa") == "NO") & (pl.col("sa_real") == "YES")
    )["seq"].to_list()
    unlabeled_seqs = data.filter(pl.col("sa_real") == "UNLABELED")["seq"].to_list()

    # Get predictions for each group
    # Handle both "sequence" and "seq" column names in predictions
    seq_col = "sequence" if "sequence" in preds.columns else "seq"

    def get_preds(seqs: list[str]) -> list[float]:
        """Get mean predictions for a list of sequences."""
        filtered = preds.filter(pl.col(seq_col).is_in(seqs))
        if len(filtered) == 0:
            return []
        # Take mean across prediction columns
        pred_values = filtered[pred_key].mean_horizontal().to_list()
        # Filter out None values
        return [v for v in pred_values if v is not None]

    positive_preds = get_preds(positive_seqs)
    negative_preds = get_preds(negative_seqs)
    spy_preds = get_preds(spy_seqs)
    unlabeled_preds = get_preds(unlabeled_seqs)

    # Compute threshold from spy predictions
    if len(spy_preds) == 0:
        raise ValueError("No spy samples found in dataset. Cannot compute threshold.")

    spy_preds_arr = np.array(spy_preds)
    threshold = float(np.percentile(spy_preds_arr, cutoff * 100))

    # Count unlabeled below threshold
    unlabeled_below = sum(1 for p in unlabeled_preds if p < threshold)

    # Build analysis DataFrame
    rows = []
    for seq, pred in zip(positive_seqs, positive_preds):
        rows.append({"seq": seq, "type": "positive", "sa_prediction": pred})
    for seq, pred in zip(negative_seqs, negative_preds):
        rows.append({"seq": seq, "type": "negative", "sa_prediction": pred})
    for seq, pred in zip(spy_seqs, spy_preds):
        rows.append({"seq": seq, "type": "spy", "sa_prediction": pred})
    for seq, pred in zip(unlabeled_seqs, unlabeled_preds):
        rows.append({"seq": seq, "type": "unlabeled", "sa_prediction": pred})

    analysis_df = pl.DataFrame(rows)

    # Compute statistics
    stats = SpyStats(
        threshold=threshold,
        cutoff=cutoff,
        spy_count=len(spy_preds),
        spy_mean=float(np.mean(spy_preds)) if spy_preds else 0.0,
        spy_std=float(np.std(spy_preds)) if spy_preds else 0.0,
        spy_min=float(np.min(spy_preds)) if spy_preds else 0.0,
        spy_max=float(np.max(spy_preds)) if spy_preds else 0.0,
        positive_count=len(positive_preds),
        positive_mean=float(np.mean(positive_preds)) if positive_preds else 0.0,
        negative_count=len(negative_preds),
        negative_mean=float(np.mean(negative_preds)) if negative_preds else 0.0,
        unlabeled_count=len(unlabeled_preds),
        unlabeled_mean=float(np.mean(unlabeled_preds)) if unlabeled_preds else 0.0,
        unlabeled_below_threshold=unlabeled_below,
    )

    return threshold, stats, analysis_df


def filter_likely_positives(
    stage1_path: Path | str,
    preds_path: Path | str,
    threshold: float,
    pred_key: list[str] | None = None,
    output_path: Path | str | None = None,
) -> tuple[Path | None, dict[str, int]]:
    """Create stage2 dataset by filtering likely positives.

    Logic:
    - Remove all spies from dataset
    - From unlabeled, keep those with prediction < threshold as "likely positive"
    - Keep all true positives (sa_real="YES")
    - Keep all true negatives (sa_real="NO")

    Args:
        stage1_path: Path to stage1 dataset CSV.
        preds_path: Path to predictions CSV from infer-classifier.
        threshold: Spy threshold value from check_stage1.
        pred_key: Column name(s) for predictions. Defaults to ["model_0_sa"].
        output_path: Path for output CSV. If None, returns in-memory.

    Returns:
        Tuple of (output_path, counts_dict).
    """
    if pred_key is None:
        pred_key = ["model_0_sa"]

    stage1_path = Path(stage1_path)
    preds_path = Path(preds_path)

    # Load data
    stage1_data = pl.read_csv(stage1_path, comment_prefix="#")
    preds = pl.read_csv(preds_path, comment_prefix="#")

    # Handle both "sequence" and "seq" column names
    if "sequence" in preds.columns:
        preds = preds.rename({"sequence": "seq"})

    # Join predictions to stage1 data
    stage1_data = stage1_data.join(preds, on="seq", how="inner")

    # Compute mean prediction across model columns
    stage1_data = stage1_data.with_columns(
        pred_mean=pl.mean_horizontal(*pred_key)
    )

    # Filter unlabeled samples below threshold (likely positives)
    # These are unlabeled samples that the model predicts as positive
    inferred_positives = stage1_data.filter(
        (pl.col("sa_real") == "UNLABELED") & (pl.col("pred_mean") < threshold)
    )

    # Get true positives (including spies, but we'll restore their sa="YES")
    # Positives are sa_real="YES" (both regular positives and spies)
    positives = stage1_data.filter(pl.col("sa_real") == "YES")
    # Restore sa="YES" for all positives (spies had sa="NO")
    positives = positives.with_columns(pl.lit("YES").alias("sa"))

    # Get true negatives
    negatives = stage1_data.filter(
        (pl.col("sa_real") == "NO") & (pl.col("sa") == "NO")
    )

    # Combine: positives + inferred positives (from unlabeled) + negatives
    # Note: inferred positives keep their original sa value (which should be "NO" or similar)
    # But we want to mark them as positive for stage2 training
    # Actually, looking at the reference, unlabeled samples keep their sa value
    # and are just included in the dataset

    # Select only the columns we need
    cols_to_keep = ["seq", "sa", "sa_real"]
    if "kcat/Km" in stage1_data.columns:
        cols_to_keep.append("kcat/Km")

    stage2_data = pl.concat([
        positives.select(cols_to_keep),
        inferred_positives.select(cols_to_keep),
        negatives.select(cols_to_keep),
    ]).unique()

    # Count statistics
    counts = {
        "positives": len(positives),
        "inferred_positives": len(inferred_positives),
        "negatives": len(negatives),
        "total": len(stage2_data),
    }

    # Write output
    if output_path is not None:
        output_path = Path(output_path)
        stage2_data.write_csv(output_path)
        return output_path, counts

    return output_path, counts


def run_filter_pipeline(
    stage1_path: Path | str,
    preds_path: Path | str,
    output_dir: Path | str,
    cutoff: float = DEFAULT_CUTOFF,
    pred_key: list[str] | None = None,
) -> tuple[Path, Path]:
    """Run full filter pipeline: check_stage1 + filter_likely_positives.

    Args:
        stage1_path: Path to stage1 dataset CSV.
        preds_path: Path to predictions CSV from infer-classifier.
        output_dir: Directory for output files.
        cutoff: Percentile cutoff for threshold (default: 0.15).
        pred_key: Column name(s) for predictions. Defaults to ["model_0_sa"].

    Returns:
        Tuple of (stage2_dataset_path, report_path).
    """
    if pred_key is None:
        pred_key = ["model_0_sa"]

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Analyze spy predictions and compute threshold
    threshold, stats, analysis_df = check_stage1(
        stage1_path=stage1_path,
        preds_path=preds_path,
        pred_key=pred_key,
        cutoff=cutoff,
    )

    # Step 2: Filter likely positives
    stage2_path = output_dir / "stage2_dataset.csv"
    _, counts = filter_likely_positives(
        stage1_path=stage1_path,
        preds_path=preds_path,
        threshold=threshold,
        pred_key=pred_key,
        output_path=stage2_path,
    )

    # Step 3: Write report
    report = {
        "stage": "filter-likely-pos",
        "stage1_path": str(stage1_path),
        "preds_path": str(preds_path),
        "cutoff": cutoff,
        "pred_key": pred_key,
        "threshold": threshold,
        "spy_stats": stats.to_dict(),
        "counts": counts,
    }

    report_path = output_dir / "filter_report.json"
    report_path.write_text(json.dumps(report, indent=2))

    # Also save analysis DataFrame for debugging/visualization
    analysis_path = output_dir / "analysis.csv"
    analysis_df.write_csv(analysis_path)

    return stage2_path, report_path
