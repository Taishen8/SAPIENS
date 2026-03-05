"""
Training script with support for multi-task learning.

Features:
=========

1. Device Selection:
   - Set 'device' parameter to specify which device to use (e.g., 'cuda:0', 'cuda:1', 'cpu')
   - Set 'device' to 'auto' to automatically select the best available device

2. Single Fold Training:
   - Set 'single_fold' parameter to train only a specific fold (0-indexed)
   - Much faster for quick experiments or when you only need one fold
   - Example: single_fold=0 trains only fold 0

3. Reproducible Fold Separation:
   - Set 'seed' parameter to ensure reproducible fold separation
   - Same seed will always produce the same fold splits
   - Default seed is 42

Usage Examples:
===============

# Train all folds on GPU 0 with seed 42
python train_tune.py --device cuda:0 --seed 42

# Train only fold 0 on GPU 1 with seed 123
python train_tune.py --device cuda:1 --seed 123 --single_fold 0

Configuration Parameters:
========================

- device (str): Device to use ('cuda:0', 'cuda:1', 'cpu', 'auto')
- seed (int): Random seed for reproducible fold separation (default: 42)
- single_fold (int|None): If set, train only this fold (0-indexed), otherwise train all folds
- training_mode (TrainingMode): SINGLE_TASK, JOINT, or PARETO
- primary_task (str): Primary task for single-task training
- batch_size (int): Batch size for training
- lr (float): Learning rate
- max_epochs (int): Maximum number of epochs

Example in Python:
==================

from training.config import TrainingConfig, ModelConfig, TrainingMode
from training.train_tune import Trainer

# Configure training
params = {
    "device": "cuda:0",
    "seed": 42,
    "single_fold": 0,
    "training_mode": TrainingMode.SINGLE_TASK,
    "primary_task": "sa",
    "batch_size": 64,
    "lr": 2e-5,
}

training_config = TrainingConfig(params)
model_config = ModelConfig(training_config)

# Create trainer
trainer = Trainer(training_config, model_config, enable_plotting=False)

# Train single fold
fold_metrics, fold_history = trainer.train_single_fold(0, save_prefix="my_model")

"""

import torch
import numpy as np
from training.config import TrainingConfig, ModelConfig, TrainingMode
from training.data_manager import DataManager
from training.model_factory import ModelFactory
from training.training_engine import TrainingEngine
import joblib

# NNI is optional for standard training runs. Import lazily to avoid hard dependency.
try:
    import nni  # type: ignore
except Exception:  # pragma: no cover
    class _NNIStub:
        def get_next_parameter(self):
            return {}

        def report_intermediate_result(self, *_args, **_kwargs):
            return None

        def report_final_result(self, *_args, **_kwargs):
            return None

        def get_experiment_id(self):
            return None

    nni = _NNIStub()


class Trainer:
    """Simplified trainer that orchestrates the training process using decoupled components."""

    def __init__(self, training_config=None, model_config=None, enable_plotting=False):
        self.training_config = training_config or TrainingConfig()
        self.model_config = model_config or ModelConfig(self.training_config)
        self.enable_plotting = enable_plotting

        # Initialize components
        self.data_manager = DataManager(self.training_config, self.model_config)
        self.training_engine = TrainingEngine(
            self.training_config, self.model_config, self.data_manager
        )

        # Setup data
        self.dataset, self.folds = self.data_manager.setup_dataset()

        # Initialize plotter if enabled
        self.plotter = None
        if self.enable_plotting:
            try:
                from visualization.plot_utils import MetricsPlotter
                self.plotter = MetricsPlotter(
                    n_folds=self.model_config.n_folds, figsize=(15, 8), update_freq=1
                )
            except ImportError:
                print("Warning: Visualization module not available, plotting disabled")

        # Print device information
        print(f"Training on device: {self.model_config.device}")

    def train_fold(self, test_fold, save_prefix="model", output_dir=None):
        """Train a single fold"""
        # Clean up GPU memory
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Create model, loss, and optimizers
        predictor = ModelFactory.create_model(self.training_config, self.model_config)
        loss_fn, task_losses, primary_task = ModelFactory.create_loss_function(
            self.training_config, self.model_config, predictor
        )
        optimizer, head_optimizers = ModelFactory.create_optimizers(
            self.training_config, self.model_config, predictor, task_losses
        )

        # Train the fold
        best_metrics, metrics_history = self.training_engine.train_fold(
            predictor,
            loss_fn,
            task_losses,
            primary_task,
            optimizer,
            head_optimizers,
            test_fold,
            save_prefix,
            self.plotter,
            output_dir=output_dir,
        )

        return best_metrics, metrics_history

    def train_single_fold(self, fold_idx, save_prefix="model", output_dir=None):
        """Train a single specified fold"""
        if fold_idx < 0 or fold_idx >= self.model_config.n_folds:
            raise ValueError(
                f"Invalid fold index {fold_idx}. Must be between 0 and {self.model_config.n_folds-1}"
            )

        print(f"Training fold {fold_idx} only...")
        return self.train_fold(fold_idx, save_prefix, output_dir=output_dir)

    def infer(
        self,
        data_path,
        model_paths,
        output_path=None,
        save_embeddings=False,
        umap_models=[],
        quantize=False,
    ):
        """Run inference on new data using the provided model paths"""
        # Create a model instance for inference
        predictor = ModelFactory.create_model(self.training_config, self.model_config)

        # Use training engine for inference
        return self.training_engine.infer(
            predictor,
            data_path,
            model_paths,
            output_path,
            save_embeddings,
            quantize,
            umap_models,
        )


def main():
    """Main training function"""
    # Get parameters from NNI if available
    optimized_params = nni.get_next_parameter()
    training_config = TrainingConfig(optimized_params)
    model_config = ModelConfig(training_config)

    # Enable plotting when not running under NNI
    enable_plotting = not nni.get_experiment_id()
    trainer = Trainer(training_config, model_config, enable_plotting=enable_plotting)

    results = []
    test_results = []

    # Check if single fold training is requested
    single_fold = training_config.params.get("single_fold", None)

    if single_fold is not None:
        # Train only the specified fold
        print(f"Training single fold {single_fold} on device {model_config.device}")

        fold_metrics, fold_history = trainer.train_single_fold(single_fold)
        test_results.append(fold_history)

        # Report results to NNI
        if training_config.params["training_mode"] == TrainingMode.SINGLE_TASK:
            primary_task = training_config.params["primary_task"]
            primary_metric = next(
                iter(model_config.task_configs[primary_task]["metrics"].keys())
            )
            nni.report_intermediate_result(
                fold_metrics[f"{primary_task}_{primary_metric}"]
            )
        else:
            nni.report_intermediate_result(
                fold_metrics[training_config.params["result"]]
            )

        results.append(fold_metrics)

        # For single fold, report the fold result as final result
        if training_config.params["training_mode"] == TrainingMode.SINGLE_TASK:
            primary_task = training_config.params["primary_task"]
            primary_metric = next(
                iter(model_config.task_configs[primary_task]["metrics"].keys())
            )
            nni.report_final_result(fold_metrics[f"{primary_task}_{primary_metric}"])
        else:
            nni.report_final_result(fold_metrics[training_config.params["result"]])
    else:
        # Train all folds (original behavior)
        for test_fold in range(model_config.n_folds):
            fold_metrics, fold_history = trainer.train_fold(test_fold)
            test_results.append(fold_history)

            # Report intermediate results to NNI
            if training_config.params["training_mode"] == TrainingMode.SINGLE_TASK:
                primary_task = training_config.params["primary_task"]
                primary_metric = next(
                    iter(model_config.task_configs[primary_task]["metrics"].keys())
                )
                nni.report_intermediate_result(
                    fold_metrics[f"{primary_task}_{primary_metric}"]
                )
            else:
                # For joint/pareto training, report the specified result metric
                nni.report_intermediate_result(
                    fold_metrics[training_config.params["result"]]
                )

            results.append(fold_metrics)

        # Calculate and report final results for all folds
        # Calculate mean metrics for each task
        final_metrics = {}
        for task_name, task_config in model_config.task_configs.items():
            for metric_name in task_config["metrics"].keys():
                metric_key = f"{task_name}_{metric_name}"
                values = [r[metric_key] for r in results if metric_key in r]
                if values:
                    final_metrics[metric_key] = np.mean(values)

        # Report final result to NNI
        if training_config.params["training_mode"] == TrainingMode.SINGLE_TASK:
            primary_task = training_config.params["primary_task"]
            primary_metric = next(
                iter(model_config.task_configs[primary_task]["metrics"].keys())
            )
            nni.report_final_result(
                final_metrics[f"{primary_task}_{primary_metric}"]
            )
        else:
            nni.report_final_result(final_metrics[training_config.params["result"]])

    # Save detailed results
    with open("training_results.csv", "w") as f:
        # Write header
        if test_results:
            metrics = list(test_results[0][0].keys())
            metrics = [metric for metric in metrics if "ref" not in metric]
            f.write("fold,epoch," + ",".join(metrics) + "\n")

            # Write results
            for fold, fold_history in enumerate(test_results):
                actual_fold = single_fold if single_fold is not None else fold
                for epoch, metrics_dict in enumerate(fold_history):
                    values = [str(metrics_dict.get(m, "")) for m in metrics]
                    f.write(f"{actual_fold},{epoch}," + ",".join(values) + "\n")


if __name__ == "__main__":
    main()

