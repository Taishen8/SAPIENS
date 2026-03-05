"""Peptide screening module for Stage 9 of the peptide pipeline.

This module runs inference on HXH motif heptapeptides using trained MTL models.
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path
from typing import Any

import polars as pl
import torch


def screen_peptides(
    data_path: str | Path,
    model_dir: str | Path,
    run_dir: str | Path,
    config_path: str | Path | None = None,
    model_prefix: str = "mtl_model",
    output_name: str = "screen_predictions.csv",
    chunk_size: int | None = None,
    batch_size: int = 1024,
) -> Path:
    """
    Run inference on peptide sequences using trained MTL model(s).
    
    This is the final inference stage that screens ~9.4M HXH motif heptapeptides
    using the trained multi-task learning model.
    
    Args:
        data_path: Path to CSV file with sequences (must have 'seq' column)
        model_dir: Directory containing trained MTL model files (.gz)
        run_dir: Directory for run artifacts (outputs, reports)
        config_path: Optional path to YAML config file
        model_prefix: Prefix to filter model files (default: mtl_model)
        output_name: Name for output predictions file
        chunk_size: Optional chunk size for processing large datasets.
                   If None, processes all sequences at once.
        batch_size: Batch size for inference (default: 1024)
        
    Returns:
        Path to the predictions CSV file
        
    Output CSV columns:
        - seq: Original peptide sequence
        - sa_pred: Self-assembly prediction (mean across models)
        - kcat_km_pred: kcat/Km prediction (mean across models)
        - seq_rebuild_pred: Sequence reconstruction score (mean across models)
        - Additional per-model columns if multiple models used
    """
    # Add src to path for imports
    sys.path.insert(0, str(Path(__file__).parent.parent.parent))
    
    from training.config import TrainingConfig, ModelConfig, TrainingMode
    from training.train_tune import Trainer
    
    data_path = Path(data_path)
    model_dir = Path(model_dir)
    run_dir = Path(run_dir)
    
    if not data_path.exists():
        raise FileNotFoundError(f"Data file not found: {data_path}")
    if not model_dir.exists():
        raise FileNotFoundError(f"Model directory not found: {model_dir}")
    
    run_dir.mkdir(parents=True, exist_ok=True)
    
    # Find model files
    model_pattern = str(model_dir / f"{model_prefix}*.gz")
    model_paths = sorted(glob.glob(model_pattern))
    
    if not model_paths:
        # Try without prefix as fallback
        model_pattern = str(model_dir / "*.gz")
        model_paths = sorted(glob.glob(model_pattern))
    
    if not model_paths:
        raise FileNotFoundError(f"No models found in: {model_dir}")
    
    print(f"Found {len(model_paths)} model(s) for screening")
    
    # Load config or use defaults
    if config_path is not None:
        config_path = Path(config_path)
        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        from training.config_loader import load_experiment_config
        training_config, model_config = load_experiment_config(str(config_path))
    else:
        # Default MTL config for inference
        config_params: dict[str, Any] = {
            "training_mode": TrainingMode.PARETO,
            "batch_size": batch_size,
            "embd_type": "chemphy",
        }
        training_config = TrainingConfig(config_params)
        model_config = ModelConfig(training_config)
    
    # Handle device fallback
    device = training_config.params.get("device", "cuda:0")
    if device.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU")
        training_config.params["device"] = "cpu"
        model_config.device = torch.device("cpu")
    
    # Set data path for model config
    model_config.data_path = str(data_path)
    model_config.dataset_size = 1000  # Dummy value for initialization
    
    output_path = run_dir / output_name
    
    # Check if chunking is needed
    if chunk_size is not None:
        predictions_df = _screen_chunked(
            data_path=data_path,
            model_paths=model_paths,
            training_config=training_config,
            model_config=model_config,
            chunk_size=chunk_size,
            run_dir=run_dir,
        )
        predictions_df.write_csv(output_path)
    else:
        # Process all at once
        trainer = Trainer(training_config, model_config, enable_plotting=False)
        
        predictions_df, _ = trainer.infer(
            data_path=str(data_path),
            model_paths=model_paths,
            output_path=str(output_path),
            save_embeddings=False,
        )
    
    # Post-process predictions to create summary columns
    predictions_df = _add_summary_columns(predictions_df)
    predictions_df.write_csv(output_path)
    
    # Create report
    report = _create_report(
        data_path=data_path,
        model_dir=model_dir,
        model_paths=model_paths,
        output_path=output_path,
        predictions_df=predictions_df,
        chunk_size=chunk_size,
    )
    
    report_path = run_dir / "screen_peptides_report.json"
    report_path.write_text(json.dumps(report, indent=2))
    
    print(f"Screening complete:")
    print(f"  Predictions: {output_path}")
    print(f"  Sequences screened: {len(predictions_df)}")
    print(f"  Report: {report_path}")
    
    return output_path


def _screen_chunked(
    data_path: Path,
    model_paths: list[str],
    training_config: Any,
    model_config: Any,
    chunk_size: int,
    run_dir: Path,
) -> pl.DataFrame:
    """
    Process large datasets in chunks to manage memory.
    
    Args:
        data_path: Path to input CSV
        model_paths: List of model file paths
        training_config: Training configuration
        model_config: Model configuration
        chunk_size: Number of sequences per chunk
        run_dir: Directory for temporary chunk outputs
        
    Returns:
        Combined predictions DataFrame
    """
    from training.train_tune import Trainer
    
    # Read input data
    input_df = pl.read_csv(data_path)
    total_sequences = len(input_df)
    
    print(f"Processing {total_sequences} sequences in chunks of {chunk_size}")
    
    chunk_results = []
    num_chunks = (total_sequences + chunk_size - 1) // chunk_size
    
    for chunk_idx in range(num_chunks):
        start_idx = chunk_idx * chunk_size
        end_idx = min(start_idx + chunk_size, total_sequences)
        
        print(f"Processing chunk {chunk_idx + 1}/{num_chunks} "
              f"(sequences {start_idx + 1}-{end_idx})")
        
        # Extract chunk
        chunk_df = input_df.slice(start_idx, end_idx - start_idx)
        
        # Write chunk to temporary file
        chunk_path = run_dir / f"_chunk_{chunk_idx}.csv"
        chunk_df.write_csv(chunk_path)
        
        # Update model config for this chunk
        model_config.data_path = str(chunk_path)
        
        # Create trainer and run inference
        trainer = Trainer(training_config, model_config, enable_plotting=False)
        
        chunk_output_path = run_dir / f"_chunk_{chunk_idx}_predictions.csv"
        
        chunk_predictions, _ = trainer.infer(
            data_path=str(chunk_path),
            model_paths=model_paths,
            output_path=str(chunk_output_path),
            save_embeddings=False,
        )
        
        chunk_results.append(chunk_predictions)
        
        # Clean up temporary files
        chunk_path.unlink(missing_ok=True)
        chunk_output_path.unlink(missing_ok=True)
        
        # Clear GPU memory between chunks
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    # Combine all chunks
    combined_df = pl.concat(chunk_results)
    
    return combined_df


def _add_summary_columns(predictions_df: pl.DataFrame) -> pl.DataFrame:
    """
    Add summary columns that aggregate predictions across models.
    
    Creates:
        - sa_pred: Mean of all sa prediction columns
        - kcat_km_pred: Mean of all kcat/Km prediction columns  
        - seq_rebuild_pred: Mean of all reconstruction prediction columns
    
    Handles both direct column names (sa, kcat/Km, reconstruction) and
    prefixed column names from MTL models (model_0_sa, model_0_kcat/Km, etc.)
    """
    # Find prediction columns for each task
    # Look for columns that end with '_sa' or are exactly 'sa' (but not 'seq')
    sa_cols = [c for c in predictions_df.columns 
               if (c.lower() == 'sa' or c.lower().endswith('_sa'))
               and c != "seq" and "umap" not in c.lower()]
    
    # Look for columns containing 'kcat' (handles both 'kcat/Km' and 'model_0_kcat/Km')
    kcat_cols = [c for c in predictions_df.columns 
                 if "kcat" in c.lower() and "umap" not in c.lower()]
    
    # Look for columns containing 'reconstruction' or 'rebuild'
    recon_cols = [c for c in predictions_df.columns 
                  if ("reconstruction" in c.lower() or "rebuild" in c.lower())
                  and "umap" not in c.lower()]
    
    # Add mean columns if we have predictions
    if sa_cols:
        predictions_df = predictions_df.with_columns(
            pl.mean_horizontal(*sa_cols).alias("sa_pred")
        )
    
    if kcat_cols:
        predictions_df = predictions_df.with_columns(
            pl.mean_horizontal(*kcat_cols).alias("kcat_km_pred")
        )
    
    if recon_cols:
        predictions_df = predictions_df.with_columns(
            pl.mean_horizontal(*recon_cols).alias("seq_rebuild_pred")
        )
    
    return predictions_df


def _create_report(
    data_path: Path,
    model_dir: Path,
    model_paths: list[str],
    output_path: Path,
    predictions_df: pl.DataFrame,
    chunk_size: int | None,
) -> dict[str, Any]:
    """Create a report summarizing the screening run."""
    report: dict[str, Any] = {
        "stage": "screen_peptides",
        "data_path": str(data_path),
        "model_dir": str(model_dir),
        "model_paths": model_paths,
        "output_path": str(output_path),
        "num_sequences": len(predictions_df),
        "num_models": len(model_paths),
        "chunk_size": chunk_size,
    }
    
    # Add summary statistics for each prediction type
    stats: dict[str, dict[str, float]] = {}
    
    for col in ["sa_pred", "kcat_km_pred", "seq_rebuild_pred"]:
        if col in predictions_df.columns:
            values = predictions_df[col].drop_nulls().cast(pl.Float64)
            if len(values) > 0:
                mean_val = values.mean()
                std_val = values.std()
                min_val = values.min()
                max_val = values.max()
                median_val = values.median()
                stats[col] = {
                    "mean": float(mean_val) if mean_val is not None else 0.0,  # type: ignore[arg-type]
                    "std": float(std_val) if std_val is not None else 0.0,  # type: ignore[arg-type]
                    "min": float(min_val) if min_val is not None else 0.0,  # type: ignore[arg-type]
                    "max": float(max_val) if max_val is not None else 0.0,  # type: ignore[arg-type]
                    "median": float(median_val) if median_val is not None else 0.0,  # type: ignore[arg-type]
                }
    
    report["prediction_stats"] = stats
    
    return report
