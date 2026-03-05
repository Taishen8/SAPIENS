from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import torch


def train_stage1_model(
    config_path: str | Path,
    data_path: str | Path,
    run_dir: str | Path,
    seed: int = 42,
    fold: int = 0,
    save_prefix: str = "stage1_model",
) -> Path:
    """
    Train a model on stage1 PU learning dataset.
    
    Wraps Trainer.train_single_fold() with run-dir aware outputs.
    """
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
    
    run_dir.mkdir(parents=True, exist_ok=True)
    models_dir = run_dir / "models"
    results_dir = run_dir / "results"
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    
    overrides: dict[str, Any] = {
        "runtime": {"seed": seed},
        "data": {"data_path": str(data_path)},
    }
    
    training_config, model_config = load_experiment_config(str(config_path), overrides)
    
    device = training_config.params.get("device", "cuda:0")
    if device.startswith("cuda") and not torch.cuda.is_available():
        print(f"CUDA not available, falling back to CPU")
        training_config.params["device"] = "cpu"
        model_config.device = "cpu"
    
    trainer = Trainer(training_config, model_config, enable_plotting=False)
    
    best_metrics, metrics_csv_path = trainer.train_single_fold(
        fold_idx=fold,
        save_prefix=save_prefix,
        output_dir=str(run_dir),
    )
    
    best_epoch = best_metrics.get("best_epoch", 0)
    best_model_filename = f"{save_prefix}_fold_{fold}_epoch_{best_epoch}.gz"
    best_model_path = models_dir / best_model_filename
    
    report = {
        "stage": "train_stage1",
        "seed": seed,
        "fold": fold,
        "config_path": str(config_path),
        "data_path": str(data_path),
        "best_epoch": best_epoch,
        "best_model_path": str(best_model_path),
        "metrics_csv_path": str(metrics_csv_path),
        "best_metrics": {k: float(v) if isinstance(v, (int, float)) else v 
                        for k, v in best_metrics.items()},
    }
    
    report_path = run_dir / "train_classifier_report.json"
    report_path.write_text(json.dumps(report, indent=2))
    
    return best_model_path
