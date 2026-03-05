from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import yaml

from training.config import ModelConfig, TrainingConfig, TrainingMode
from training.metrics import get_kcat_km_metrics
from training.model_presets import get_model_preset


def _deep_update(base: Dict[str, Any], patch: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively update a nested dict."""
    for k, v in patch.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


def _get(d: Dict[str, Any], path: str, default=None):
    cur: Any = d
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


def _as_training_mode(mode: str) -> TrainingMode:
    try:
        return TrainingMode(mode)
    except Exception as e:
        raise ValueError(
            f"Invalid training.mode: {mode!r}. Expected one of: {[m.value for m in TrainingMode]}"
        ) from e


def load_experiment_config(
    yaml_path: str, overrides: Optional[Dict[str, Any]] = None
) -> Tuple[TrainingConfig, ModelConfig]:
    """
    Load TrainingConfig + ModelConfig from a YAML file.

    Schema (high-level):
      runtime: {device, seed, single_fold}
      training:
        {mode, lr, weight_decay, batch_size, patience, result, minimize_metric, primary_task,
         tasks, loss_weights, pareto_alpha, pareto_max_iterations, pareto_tolerance,
         recon_weight, use_reconstruction}
        pareto: {max_iterations, tolerance}  # alternative nested form
      model: {preset, hidden_dim_head, hidden_dim_pep, num_heads_pep, dim_feedforward, n_en, n_de, dropout_head, dropout_pep, chemphy, noise, pos_embd, embd_type, feature_file}
      data: {data_path, dataset_size, n_folds, max_epochs, pad_len}
      tasks: {tasks, kcat_km_mode, kcat_km_threshold, sa_class_weights, kcat_km_class_weights}
    """
    with open(yaml_path, "r") as f:
        raw = yaml.safe_load(f) or {}

    if overrides:
        _deep_update(raw, overrides)

    # --- TrainingConfig params ---
    params: Dict[str, Any] = {}

    # runtime
    device = _get(raw, "runtime.device")
    if device is not None:
        params["device"] = device
    seed = _get(raw, "runtime.seed")
    if seed is not None:
        params["seed"] = seed
    single_fold = _get(raw, "runtime.single_fold")
    if single_fold is not None:
        params["single_fold"] = single_fold

    # training
    mode = _get(raw, "training.mode")
    if mode is not None:
        params["training_mode"] = _as_training_mode(mode)

    # direct-mapped scalar params (only set if present)
    for key in [
        "lr",
        "weight_decay",
        "batch_size",
        "patience",
        "result",
        "minimize_metric",
        "primary_task",
        "pareto_alpha",
        "pareto_max_iterations",
        "pareto_tolerance",
        "recon_weight",
        "use_reconstruction",
        "loss_weights",
        "chemphy",
        "noise",
        "pos_embd",
        "embd_type",
        "feature_file",
        "dropout_head",
        "dropout_pep",
        "hidden_dim_head",
        "hidden_dim_pep",
        "num_heads_pep",
        "dim_feedforward",
        "n_en",
        "n_de",
        # Backbone selection and configuration
        "backbone_type",
        "cnn_variant",
        "lstm_variant",
        "gru_variant",
        "cnn_num_layers",
        "cnn_kernel_sizes",
        "cnn_channels",
        "cnn_pool_sizes",
        "cnn_activation",
        "cnn_padding",
        "cnn_batch_norm",
        "lstm_num_layers",
        "lstm_attention_dim",
        "gru_num_layers",
        "gru_attention_dim",
        "activation",
        "pos_embd_n",
    ]:
        v = _get(raw, f"training.{key}", default=None)
        if v is None:
            v = _get(raw, f"model.{key}", default=None)
        if v is not None:
            params[key] = v
    
    # Coerce float parameters (YAML might load them as strings, especially scientific notation)
    float_keys = ["pareto_alpha", "pareto_tolerance", "recon_weight", "lr", "weight_decay", 
                  "dropout_head", "dropout_pep"]
    for key in float_keys:
        if key in params and params[key] is not None:
            if isinstance(params[key], str):
                params[key] = float(params[key])
            elif isinstance(params[key], (int, float)):
                params[key] = float(params[key])
    
    # Coerce int parameters
    int_keys = ["pareto_max_iterations", "batch_size", "patience"]
    for key in int_keys:
        if key in params and params[key] is not None:
            if isinstance(params[key], str):
                params[key] = int(params[key])
            elif isinstance(params[key], (int, float)):
                params[key] = int(params[key])
    
    # tasks list can be specified under training.tasks or tasks.tasks
    tasks_list = _get(raw, "training.tasks", default=None)
    if tasks_list is None:
        tasks_list = _get(raw, "tasks.tasks", default=None)
    if tasks_list is not None:
        params["tasks"] = tasks_list

    # pareto solver params can also be provided under training.pareto.{max_iterations,tolerance}
    pareto_max_iterations = _get(raw, "training.pareto.max_iterations")
    if pareto_max_iterations is not None:
        params["pareto_max_iterations"] = int(pareto_max_iterations)
    pareto_tolerance = _get(raw, "training.pareto.tolerance")
    if pareto_tolerance is not None:
        params["pareto_tolerance"] = float(pareto_tolerance)

    # model preset (applied as defaults, overridden by explicit model.* fields)
    preset = _get(raw, "model.preset")
    if preset is not None:
        preset_params = get_model_preset(preset)
        preset_params.update({k: v for k, v in params.items() if k in preset_params})
        # keep the rest (training/runtime) as-is
        for k, v in preset_params.items():
            params[k] = v

    # tasks
    sa_w = _get(raw, "tasks.sa_class_weights")
    if sa_w is not None:
        params["sa_class_weights"] = sa_w
    kcat_w = _get(raw, "tasks.kcat_km_class_weights")
    if kcat_w is not None:
        params["kcat_km_class_weights"] = kcat_w

    training_config = TrainingConfig(params)

    # --- ModelConfig ---
    kcat_km_mode = _get(raw, "tasks.kcat_km_mode", default="binary")
    model_config = ModelConfig(training_config, kcat_km_mode=kcat_km_mode)

    # data-related overrides
    data_path = _get(raw, "data.data_path")
    if data_path is not None:
        model_config.data_path = data_path

    # Allow feature_file to be configured under data.* (common in experiment configs),
    # but it must flow into TrainingConfig.params because ModelFactory reads it from there.
    feature_file = _get(raw, "data.feature_file")
    if feature_file is not None:
        training_config.params["feature_file"] = feature_file

    dataset_size = _get(raw, "data.dataset_size")
    if dataset_size is not None:
        model_config.dataset_size = int(dataset_size)

    n_folds = _get(raw, "data.n_folds")
    if n_folds is not None:
        model_config.n_folds = int(n_folds)

    max_epochs = _get(raw, "data.max_epochs")
    if max_epochs is not None:
        model_config.max_epochs = int(max_epochs)

    pad_len = _get(raw, "data.pad_len")
    if pad_len is not None:
        model_config.pad_len = int(pad_len)

    early_stopping_window = _get(raw, "data.early_stopping_window")
    if early_stopping_window is not None:
        model_config.early_stopping_window = int(early_stopping_window)

    # task thresholds
    kcat_km_threshold = _get(raw, "tasks.kcat_km_threshold")
    if kcat_km_threshold is not None:
        model_config.kcat_km_threshold = float(kcat_km_threshold)

        # Update metrics dict to reflect the new threshold if in binary mode
        task_type = model_config.task_configs.get("kcat/Km", {}).get("type")
        if task_type != "regression":
            model_config.task_configs["kcat/Km"]["metrics"] = get_kcat_km_metrics(
                "binary", model_config.kcat_km_threshold
            )

        # Update loss threshold too
        if "kcat/Km" in model_config.task_configs:
            model_config.task_configs["kcat/Km"]["loss_params"]["threshold"] = float(
                kcat_km_threshold
            )

    return training_config, model_config


