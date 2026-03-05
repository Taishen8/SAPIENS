from __future__ import annotations

import glob
import json
import sys
from pathlib import Path
from typing import Any

import torch


def infer_stage1_model(
    data_path: str | Path,
    model_dir: str | Path,
    run_dir: str | Path,
    config_path: str | Path | None = None,
    model_prefix: str = "stage1_model",
    output_name: str = "predictions.csv",
) -> Path:
    """
    Run inference using trained stage1 model(s).
    
    Output format is compatible with stage7 (check_stage1/make_stage2).
    """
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
    
    model_pattern = str(model_dir / f"{model_prefix}*.gz")
    model_paths = sorted(glob.glob(model_pattern))
    
    if not model_paths:
        raise FileNotFoundError(f"No models found matching pattern: {model_pattern}")
    
    if config_path is not None:
        config_path = Path(config_path)
        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        from training.config_loader import load_experiment_config
        training_config, model_config = load_experiment_config(str(config_path))
        
        # Fix relative feature_file path - convert to absolute from repo root
        feature_file = training_config.params.get("feature_file")
        if feature_file and not Path(feature_file).is_absolute():
            repo_root = Path(__file__).parent.parent.parent.parent
            abs_feature_file = repo_root / feature_file
            if abs_feature_file.exists():
                training_config.params["feature_file"] = str(abs_feature_file)
    else:
        config_params: dict[str, Any] = {
            "training_mode": TrainingMode.SINGLE_TASK,
            "primary_task": "sa",
            "batch_size": 1024,
            "embd_type": "chemphy",
        }
        training_config = TrainingConfig(config_params)
        model_config = ModelConfig(training_config)
        
        # Fix default feature_file path
        feature_file = training_config.params.get("feature_file")
        if feature_file and not Path(feature_file).is_absolute():
            repo_root = Path(__file__).parent.parent.parent.parent
            abs_feature_file = repo_root / feature_file
            if abs_feature_file.exists():
                training_config.params["feature_file"] = str(abs_feature_file)
    
    device = training_config.params.get("device", "cuda:0")
    if device.startswith("cuda") and not torch.cuda.is_available():
        print(f"CUDA not available, falling back to CPU")
        training_config.params["device"] = "cpu"
        model_config.device = "cpu"
    
    model_config.data_path = str(data_path)
    model_config.dataset_size = 1000
    
    trainer = Trainer(training_config, model_config, enable_plotting=False)
    
    output_path = run_dir / output_name
    
    predictions_df, _ = trainer.infer(
        data_path=str(data_path),
        model_paths=model_paths,
        output_path=str(output_path),
        save_embeddings=False,
    )
    
    report = {
        "stage": "infer_stage1",
        "data_path": str(data_path),
        "model_dir": str(model_dir),
        "model_paths": model_paths,
        "output_path": str(output_path),
        "num_sequences": len(predictions_df),
        "num_models": len(model_paths),
    }
    
    report_path = run_dir / "infer_classifier_report.json"
    report_path.write_text(json.dumps(report, indent=2))
    
    return output_path
