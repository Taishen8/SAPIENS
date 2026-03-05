import torch
from enum import Enum
from pathlib import Path
from training.losses.task_losses import SALoss, KcatKmLoss, SequenceReconstructionLoss
from data.datasets.dataset import alphabet
from training.metrics import (
    accuracy_pos,
    f1_pos,
    get_kcat_km_metrics,
    gmean_pos,
    pr_auc_pos,
    roc_auc_pos,
)
from training.model_presets import MODEL_2


class TrainingMode(Enum):
    SINGLE_TASK = "single_task"
    JOINT = "joint"
    PARETO = "pareto"


class TrainingConfig:
    def __init__(self, params=None):
        self.default_params = {
            "lr": 2e-5,
            "weight_decay": 1e-3,
            "batch_size": 256,
            "dropout_head": 0.2,
            "dropout_pep": 0.2,
            "chemphy": True,
            "noise": False,
            "pos_embd": True,
            "embd_type": "chemphy",
            "feature_file": str(Path(__file__).parent.parent.parent / "data" / "processed" / "SP5.csv"),
            # Device and reproducibility parameters
            "device": "cuda:0",  # Device to use for training
            "seed": 42,  # Seed for reproducible fold separation
            "single_fold": None,  # If specified, train only this fold (0-indexed)
            # Multi-task learning parameters
            "training_mode": TrainingMode.PARETO,
            "primary_task": "sa",
            "tasks": ["sa", "kcat/Km", "reconstruction"],  # List of tasks to include: ["sa", "kcat/Km", "reconstruction"]
            "loss_weights": [1.0, 1.0, 2.0],  # [sa_weight, kcat_km_weight, recon_weight] - order matches tasks list
            "pareto_alpha": 0.2,  # Hyperparameter for Pareto optimization
            # Pareto optimizer (Frank-Wolfe) solver parameters
            # NOTE: pareto_alpha is currently not used by ParetoLoss; the solver params below are.
            "pareto_max_iterations": 100,
            "pareto_tolerance": 1e-4,
            "patience": 50,
            # Sequence reconstruction parameters
            "use_reconstruction": True,  # Whether to use sequence reconstruction (deprecated, use tasks list instead)
            "recon_weight": 5.0,  # Weight for reconstruction loss
            "result": "sa_auroc",  # Metric to track for early stopping and model selection
            "minimize_metric": False,  # If True, minimize the metric; if False, maximize it
            # Class weights for handling imbalanced datasets
            "sa_class_weights": None,  # [neg_weight, pos_weight] for SA task
            "kcat_km_class_weights": None,  # [neg_weight, pos_weight] for Kcat/Km task
        }

        self.default_params.update(MODEL_2)

        self.params = self.default_params.copy()
        if params:
            self.params.update(params)

        self._coerce_types()

        # Handle single_fold parameter (keep as int or None)
        if self.params["single_fold"] is not None:
            self.params["single_fold"] = int(self.params["single_fold"])

        # Adjust hidden dimension based on number of heads
        n_heads = self.params["num_heads_pep"]
        self.params["hidden_dim_pep"] *= n_heads
        if self.params["chemphy"]:
            self.params["hidden_dim_pep"] = max(
                self.params["hidden_dim_pep"], 120 + n_heads - 120 % n_heads
            )

    def _coerce_types(self):
        """
        Coerce known integer-valued keys to int, while preserving float hyperparameters.

        This avoids accidentally truncating float hyperparameters (e.g. pareto_alpha)
        which previously happened due to broad int-casting.
        """
        int_keys = {
            "batch_size",
            "seed",
            "single_fold",
            "patience",
            "hidden_dim_head",
            "hidden_dim_pep",
            "dim_feedforward",
            "num_heads_pep",
            "n_en",
            "n_de",
        }
        for k in int_keys:
            if k in self.params and self.params[k] is not None:
                if isinstance(self.params[k], (int, float)):
                    self.params[k] = int(self.params[k])

    def set_sa_class_weights(self, neg_weight, pos_weight):
        """
        Set class weights for SA (Self-Assembly) task

        Args:
            neg_weight (float): Weight for negative class (non-self-assembling)
            pos_weight (float): Weight for positive class (self-assembling)
        """
        self.params["sa_class_weights"] = [neg_weight, pos_weight]

    def set_kcat_km_class_weights(self, neg_weight, pos_weight):
        """
        Set class weights for Kcat/Km task (only applicable in binary mode)

        Args:
            neg_weight (float): Weight for low Kcat/Km class
            pos_weight (float): Weight for high Kcat/Km class
        """
        self.params["kcat_km_class_weights"] = [neg_weight, pos_weight]

    def get_metric_direction(self):
        """
        Get the optimization direction for the current metric

        Returns:
            str: "minimize" or "maximize"
        """
        return "minimize" if self.params["minimize_metric"] else "maximize"

    def set_balanced_weights_from_data(self, sa_counts=None, kcat_km_counts=None):
        """
        Automatically set balanced class weights based on class frequencies

        Args:
            sa_counts (list): [neg_count, pos_count] for SA task
            kcat_km_counts (list): [neg_count, pos_count] for Kcat/Km task
        """
        if sa_counts is not None:
            total = sum(sa_counts)
            # Inverse frequency weighting
            neg_weight = total / (2 * sa_counts[0])
            pos_weight = total / (2 * sa_counts[1])
            self.set_sa_class_weights(neg_weight, pos_weight)

        if kcat_km_counts is not None:
            total = sum(kcat_km_counts)
            neg_weight = total / (2 * kcat_km_counts[0])
            pos_weight = total / (2 * kcat_km_counts[1])
            self.set_kcat_km_class_weights(neg_weight, pos_weight)

class ModelConfig:
    def __init__(
        self,
        training_config=None,
        kcat_km_mode="binary",  # Can be "regression" or "binary"
    ):
        # Use device from training config if available, otherwise auto-detect
        if training_config and "device" in training_config.params:
            device_str = training_config.params["device"]
            if device_str == "auto":
                self.device = torch.device(
                    "cuda:0" if torch.cuda.is_available() else "cpu"
                )
            else:
                self.device = torch.device(device_str)
        else:
            self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        self.n_folds = 5
        self.max_epochs = 300
        self.pad_len = 30 + 2
        self.early_stopping_window = 3
        self.data_path = "../data/processed/hand_data.csv"
        self.kcat_km_threshold = 0.467  # Median value for balanced classes
        self.dataset_size = 1000

        # Extract class weights and task selection from training config
        sa_class_weights = None
        kcat_km_class_weights = None
        selected_tasks = ["sa", "kcat/Km", "reconstruction"]  # Default: all tasks
        
        if training_config:
            sa_class_weights = training_config.params.get("sa_class_weights")
            kcat_km_class_weights = training_config.params.get("kcat_km_class_weights")
            
            # Get selected tasks from config, with backward compatibility
            if "tasks" in training_config.params:
                selected_tasks = training_config.params["tasks"]
            else:
                # Backward compatibility: use use_reconstruction flag
                use_reconstruction = training_config.params.get("use_reconstruction", True)
                if not use_reconstruction:
                    selected_tasks = ["sa", "kcat/Km"]

        # Validate selected tasks
        valid_tasks = {"sa", "kcat/Km", "reconstruction"}
        for task in selected_tasks:
            if task not in valid_tasks:
                raise ValueError(f"Invalid task: {task}. Valid tasks are: {valid_tasks}")
        
        if not selected_tasks:
            raise ValueError("At least one task must be selected")

        # Model architecture configuration - only add heads for selected tasks
        self.head_config = []
        self.task_configs = {}
        
        # Get Kcat/Km metrics based on mode
        kcat_km_metrics = get_kcat_km_metrics(kcat_km_mode, self.kcat_km_threshold)
        
        if "sa" in selected_tasks:
            self.head_config.append({"name": "sa", "type": "binary", "token_wise": False})
            self.task_configs["sa"] = {
                "type": "binary",
                "target_idx": -3,
                "loss_class": SALoss,
                "loss_params": {"mode": "binary", "class_weights": sa_class_weights},
                "metrics": {
                    "auroc": roc_auc_pos,
                    "aupr": pr_auc_pos,
                    "f1": f1_pos,
                    "gmean": gmean_pos,
                    "accuracy": accuracy_pos,
                },
            }
        
        if "kcat/Km" in selected_tasks:
            self.head_config.append(
                {
                    "name": "kcat/Km",
                    "type": kcat_km_mode,
                    "token_wise": False,
                }
            )
            self.task_configs["kcat/Km"] = {
                "type": kcat_km_mode,
                "target_idx": -2,
                "loss_class": KcatKmLoss,
                "loss_params": {
                    "log_transform": True if kcat_km_mode == "regression" else False,
                    "mode": kcat_km_mode,
                    "threshold": self.kcat_km_threshold,
                    "class_weights": kcat_km_class_weights,
                },
                "metrics": kcat_km_metrics,
            }
        
        if "reconstruction" in selected_tasks:
            self.head_config.append(
                {
                    "name": "reconstruction",
                    "type": "classification",
                    "num_classes": len(alphabet),
                    "token_wise": True,
                    "softmax_out": False,
                }
            )
            self.task_configs["reconstruction"] = {
                "type": "reconstruction",
                "loss_class": SequenceReconstructionLoss,
                "loss_params": {},
                "metrics": {},  # No specific metrics for reconstruction
            }

