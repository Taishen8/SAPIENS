"""Multi-task learning trainer for peptide pipeline Stage 8."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import torch


def train_mtl_model(
    config_path: str | Path,
    data_path: str | Path,
    run_dir: str | Path,
    seed: int = 42,
    fold: int = 0,
    save_prefix: str = "mtl_model",
) -> Path:
    """
    Train a multi-task learning model on stage2 dataset.
    
    This trains the final MTL model with 3 tasks:
    - Self-assembly prediction (sa) - binary classification
    - kcat/Km prediction - regression or binary
    - Sequence reconstruction - auxiliary task
    
    Args:
        config_path: Path to YAML config file (must specify multi_task mode)
        data_path: Path to stage2 dataset CSV
        run_dir: Directory for run artifacts (models, results, reports)
        seed: Random seed for reproducibility
        fold: Fold index to train (default: 0)
        save_prefix: Prefix for saved model files
        
    Returns:
        Path to the best model checkpoint
    """
    # Add src to path for imports
    sys.path.insert(0, str(Path(__file__).parent.parent.parent))
    
    from training.config_loader import load_experiment_config
    from training.train_tune import Trainer
    
    config_path = Path(config_path)
    data_path = Path(data_path)
    run_dir = Path(run_dir)
    
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    if not data_path.exists():
        raise FileNotFoundError(f"Data file not found: {data_path}")
    
    # Create output directories
    run_dir.mkdir(parents=True, exist_ok=True)
    models_dir = run_dir / "models"
    results_dir = run_dir / "results"
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    
    # Load config with overrides for MTL training
    overrides: dict[str, Any] = {
        "runtime": {"seed": seed},
        "data": {"data_path": str(data_path)},
    }
    
    training_config, model_config = load_experiment_config(str(config_path), overrides)
    
    # Validate MTL configuration
    training_mode = training_config.params.get("training_mode")
    if training_mode is None:
        raise ValueError("Config must specify training.mode (joint or pareto for MTL)")
    
    # Check that we have the expected tasks for MTL
    tasks = training_config.params.get("tasks", [])
    expected_tasks = {"sa", "kcat/Km", "reconstruction"}
    if not set(tasks).issubset(expected_tasks):
        raise ValueError(
            f"Invalid tasks in config: {tasks}. "
            f"Expected subset of: {expected_tasks}"
        )
    
    # Handle device fallback
    device = training_config.params.get("device", "cuda:0")
    if device.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU")
        training_config.params["device"] = "cpu"
        model_config.device = torch.device("cpu")
    
    # Create trainer and train
    trainer = Trainer(training_config, model_config, enable_plotting=False)
    
    best_metrics, metrics_history = trainer.train_single_fold(
        fold_idx=fold,
        save_prefix=save_prefix,
        output_dir=str(run_dir),
    )
    
    # Determine best model path
    best_epoch = best_metrics.get("best_epoch", 0)
    best_model_filename = f"{save_prefix}_fold_{fold}_epoch_{best_epoch}.gz"
    best_model_path = models_dir / best_model_filename
    
    # Create training report
    report = {
        "stage": "train_mtl",
        "seed": seed,
        "fold": fold,
        "config_path": str(config_path),
        "data_path": str(data_path),
        "training_mode": str(training_mode.value) if hasattr(training_mode, "value") else str(training_mode),
        "tasks": tasks,
        "best_epoch": best_epoch,
        "best_model_path": str(best_model_path),
        "best_metrics": {
            k: float(v) if isinstance(v, (int, float)) else v 
            for k, v in best_metrics.items()
        },
    }
    
    report_path = run_dir / "train_mtl_report.json"
    report_path.write_text(json.dumps(report, indent=2))
    
    print(f"MTL training complete:")
    print(f"  Best model: {best_model_path}")
    print(f"  Best epoch: {best_epoch}")
    print(f"  Report: {report_path}")
    
    return best_model_path
