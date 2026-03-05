from models.backbones.transformers import Predictor, pepTransformer
from models.backbones import pepCNN, pepLSTM, pepGRU
from torch.optim import Adam, AdamW
from training.config import TrainingMode
from training.losses.base import WeightedLoss, ParetoLoss
import torch


class ModelFactory:
    """Factory class for creating models, loss functions, and optimizers."""

    @staticmethod
    def create_model(training_config, model_config):
        """Create a model instance based on configuration."""
        params = training_config.params

        # Get backbone type (default to transformer for backward compatibility)
        backbone_type = params.get("backbone_type", "transformer")
        print(f"[ModelFactory] Creating model with backbone_type: {backbone_type}")

        # Common parameters for all backbones
        common_params = {
            "input_dim": 30,
            "seq_len": model_config.pad_len,
            "hidden_dim": params["hidden_dim_pep"],
            "dropout": params["dropout_pep"],
            "feature_file": params["feature_file"],
            "position_embd": params["pos_embd"],
            "use_noise": params.get("noise", False),
            "use_chemphy": params.get("chemphy", True),
            "embd_type": params.get("embd_type", "chemphy"),
        }

        # Create backbone based on type
        if backbone_type == "transformer":
            backbone = pepTransformer(
                dim_feedforward=params["dim_feedforward"],
                n_en=params["n_en"],
                n_de=params["n_de"],
                num_heads=params["num_heads_pep"],
                activation=params.get("activation", "gelu"),
                pos_embd_n=params.get("pos_embd_n", 10000),
                **common_params,
            )

        elif backbone_type == "cnn":
            variant = params.get("cnn_variant", "1d")
            backbone = pepCNN(
                variant=variant,
                num_layers=params.get("cnn_num_layers", 3),
                kernel_sizes=params.get("cnn_kernel_sizes", None),
                channels=params.get("cnn_channels", None),
                pool_sizes=params.get("cnn_pool_sizes", None),
                activation=params.get("cnn_activation", "relu"),
                padding=params.get("cnn_padding", "same"),
                batch_norm=params.get("cnn_batch_norm", False),
                pos_embd_n=params.get("pos_embd_n", 10000),
                **common_params,
            )

        elif backbone_type == "lstm":
            variant = params.get("lstm_variant", "vanilla")
            backbone = pepLSTM(
                variant=variant,
                num_layers=params.get("lstm_num_layers", 2),
                attention_dim=params.get("lstm_attention_dim", None),
                pos_embd_n=params.get("pos_embd_n", 10000),
                **common_params,
            )

        elif backbone_type == "gru":
            variant = params.get("gru_variant", "vanilla")
            backbone = pepGRU(
                variant=variant,
                num_layers=params.get("gru_num_layers", 2),
                attention_dim=params.get("gru_attention_dim", None),
                pos_embd_n=params.get("pos_embd_n", 10000),
                **common_params,
            )

        else:
            raise ValueError(
                f"Unknown backbone_type: {backbone_type}. "
                f"Supported types: transformer, cnn, lstm, gru"
            )

        predictor = Predictor(
            backbone,
            head_config=model_config.head_config,
            flatten=True,
            hidden_dim=params["hidden_dim_head"],
            dropout=params["dropout_head"],
        ).to(model_config.device)

        return predictor

    @staticmethod
    def create_loss_function(training_config, model_config, predictor=None):
        """Create loss function based on training mode."""
        params = training_config.params
        mode = params["training_mode"]

        # Initialize task-specific losses from config
        task_losses = {}
        for task_name, task_config in model_config.task_configs.items():
            loss_class = task_config["loss_class"]
            loss_params = task_config.get("loss_params", {})
            task_losses[task_name] = loss_class(**loss_params)

        if mode == TrainingMode.SINGLE_TASK:
            # Single task mode - use the specified task's loss
            primary_task = params["primary_task"]
            return task_losses[primary_task], task_losses, primary_task
        elif mode == TrainingMode.JOINT:
            # Joint training with weighted losses
            task_loss_list = []
            weights = []
            
            # Get the order of tasks from config (or use the order from task_losses dict)
            selected_tasks = params.get("tasks", list(task_losses.keys()))
            
            # Map task names to their order in selected_tasks
            task_order = {task: idx for idx, task in enumerate(selected_tasks)}
            
            # Sort task_losses by the order in selected_tasks
            sorted_tasks = sorted(task_losses.keys(), key=lambda x: task_order.get(x, 999))
            
            loss_weights = params.get("loss_weights", [1.0] * len(task_losses))
            
            for task_name in sorted_tasks:
                task_loss_list.append(task_losses[task_name])
                # Use loss_weights in order, defaulting to 1.0 if not enough weights provided
                weight_idx = task_order.get(task_name, len(weights))
                if weight_idx < len(loss_weights):
                    weights.append(loss_weights[weight_idx])
                else:
                    weights.append(1.0)

            loss_fn = WeightedLoss(task_loss_list, weights=weights)
            return loss_fn, task_losses, None
        elif mode == TrainingMode.PARETO:
            # Pareto multi-task learning
            loss_fn = ParetoLoss(
                list(task_losses.values()),
                max_iterations=params.get("pareto_max_iterations", 100),
                tolerance=params.get("pareto_tolerance", 1e-4),
            )
            return loss_fn, task_losses, None
        else:
            raise ValueError(f"Unknown training mode: {mode}")

    @staticmethod
    def create_optimizers(training_config, model_config, predictor, task_losses):
        """Create optimizers based on training mode."""
        params = training_config.params
        mode = params["training_mode"]

        if mode == TrainingMode.PARETO:
            # Create parameter groups for each head and backbone
            head_params = {
                task_name: list(predictor.heads.heads[task_name].parameters())
                for task_name in task_losses.keys()
            }
            backbone_params = list(predictor.encoder.parameters())

            # Create optimizers for each head and backbone
            head_optimizers = {
                task_name: AdamW(
                    parameters, lr=params["lr"], weight_decay=params["weight_decay"]
                )
                for task_name, parameters in head_params.items()
            }
            backbone_optimizer = AdamW(
                backbone_params, lr=params["lr"], weight_decay=params["weight_decay"]
            )

            return backbone_optimizer, head_optimizers
        else:
            # Standard optimizer for single task or joint training
            optimizer = AdamW(
                filter(lambda p: p.requires_grad, predictor.parameters()),
                lr=params["lr"],
                weight_decay=params["weight_decay"],
            )
            return optimizer, None
