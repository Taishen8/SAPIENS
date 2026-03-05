import torch
import torch.quantization
import numpy as np
from pathlib import Path
from tqdm import tqdm
from training.config import TrainingMode
import joblib
import os
import polars as pl


class TrainingEngine:
    """Core training and evaluation engine."""

    def __init__(self, training_config, model_config, data_manager):
        self.training_config = training_config
        self.model_config = model_config
        self.data_manager = data_manager
        self.device = model_config.device
        self.max_metrics = {}  # Track best metrics for each task

    def train_epoch(
        self,
        predictor,
        dataloader,
        loss_fn,
        task_losses,
        primary_task,
        optimizer,
        head_optimizers,
        epoch,
    ):
        """Train for one epoch"""
        predictor.train()
        pbar = tqdm(dataloader)

        # Initialize metric trackers for each task
        truth_preds = {}
        if self.training_config.params["training_mode"] == TrainingMode.SINGLE_TASK:
            truth_preds[primary_task] = ([], [], [])  # truths, preds, refs
        else:
            truth_preds = {task_name: ([], [], []) for task_name in task_losses.keys()}

        # Track unique sequences for metric calculation
        unique_sequences = {}  # seq_hash -> {task_name: {target, pred, ref}}

        total_loss = 0
        num_batches = 0

        for batch_data in pbar:
            # Process based on training mode
            if self.training_config.params["training_mode"] == TrainingMode.SINGLE_TASK:
                loss = self._train_single_task_batch(
                    batch_data,
                    predictor,
                    loss_fn,
                    primary_task,
                    optimizer,
                    unique_sequences,
                )
                desc = f"Epoch {epoch}, Loss {loss.item():.4f}"
                pbar.set_description(desc)

            else:  # Multi-task modes
                loss = self._train_multitask_batch(
                    batch_data,
                    predictor,
                    loss_fn,
                    task_losses,
                    optimizer,
                    head_optimizers,
                    unique_sequences,
                    epoch,
                    pbar,
                )

            if loss is not None:
                total_loss += loss.item()
                num_batches += 1

        # Populate truth_preds from unique sequences for metric calculation
        for seq_hash, seq_data in unique_sequences.items():
            for task_name, task_info in seq_data.items():
                if task_name in truth_preds:
                    truths, preds, refs = truth_preds[task_name]
                    truths.extend(task_info["target"])
                    preds.extend(task_info["pred"])
                    refs.extend(task_info["ref"])

        # Calculate metrics
        metrics = self._calculate_metrics(truth_preds)

        # Add average loss to metrics
        if num_batches > 0:
            metrics["avg_loss"] = total_loss / num_batches

        return metrics

    def _train_single_task_batch(
        self, batch_data, predictor, loss_fn, primary_task, optimizer, unique_sequences
    ):
        """Train a single batch for single task mode"""
        seq_token = batch_data[0].to(self.device)
        seq_mask = batch_data[1].to(self.device)
        target = batch_data[2].float().to(self.device)
        ref = batch_data[3]

        # Forward pass
        outputs = predictor(seq_token, seq_mask)
        output = outputs[primary_task]

        # Calculate loss
        loss = loss_fn(output, target)

        if loss > 1e-6:
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

        # Collect unique sequences for metric calculation
        for i in range(seq_token.shape[0]):
            seq_hash = hash(seq_token[i].cpu().numpy().tobytes())

            if seq_hash not in unique_sequences:
                unique_sequences[seq_hash] = {}

            # Store data for this sequence and task (only keep first occurrence)
            if primary_task not in unique_sequences[seq_hash]:
                unique_sequences[seq_hash][primary_task] = {
                    "target": [target[i].item()],
                    "pred": [output[i].item()],
                    "ref": [ref[i]],
                }

        return loss

    def _train_multitask_batch(
        self,
        batch_data,
        predictor,
        loss_fn,
        task_losses,
        optimizer,
        head_optimizers,
        unique_sequences,
        epoch,
        pbar,
    ):
        """Train a single batch for multi-task mode"""
        batch_loss = 0
        task_outputs = {}
        valid_tasks = []
        all_preds = []
        all_targets = []

        # First forward pass to collect all task outputs and losses
        for task_name in task_losses.keys():
            if task_name in batch_data:
                # Get task data
                task_data = batch_data[task_name]
                seq_token = task_data["seq_token"].to(self.device)
                seq_mask = task_data["seq_mask"].to(self.device)
                target = task_data["target"].clone().float().to(self.device)
                ref = task_data["ref"]

                data_mask = target != -1
                if len(data_mask.shape) != 1:
                    assert task_name == "reconstruction" and len(data_mask.shape) == 2
                    data_mask = data_mask.any(dim=1)
                if not data_mask.any():  # Skip if no valid data
                    continue

                seq_token = seq_token[data_mask]
                seq_mask = seq_mask[data_mask]
                target = target[data_mask]
                ref = [ref[i] for i in range(len(ref)) if data_mask[i]]

                # Forward pass for this task
                outputs = predictor(seq_token, seq_mask)
                task_output = outputs[task_name]

                # Store outputs for later use
                task_outputs[task_name] = {
                    "output": task_output,
                    "target": target,
                    "ref": ref,
                    "seq_token": seq_token,
                    "seq_mask": seq_mask,
                }

                if self.training_config.params["training_mode"] == TrainingMode.PARETO:
                    # For Pareto mode, collect predictions and targets
                    all_preds.append(task_output)
                    all_targets.append(target)
                    valid_tasks.append(task_name)
                else:  # Joint training
                    # Calculate loss directly
                    task_loss = task_losses[task_name](task_output, target)
                    batch_loss += task_loss

        # Optimization step based on training mode
        if self.training_config.params["training_mode"] == TrainingMode.PARETO:
            loss = self._train_pareto_batch(
                all_preds,
                all_targets,
                valid_tasks,
                loss_fn,
                predictor,
                head_optimizers,
                epoch,
                pbar,
            )
        elif self.training_config.params["training_mode"] == TrainingMode.JOINT:
            loss = self._train_joint_batch(batch_loss, optimizer, epoch, pbar)

        # Collect unique sequences for metric calculation
        for task_name, task_data in task_outputs.items():
            seq_token = task_data["seq_token"]
            target = task_data["target"]
            output = task_data["output"]
            ref = task_data["ref"]

            # Process each sequence in the batch
            for i in range(seq_token.shape[0]):
                seq_hash = hash(seq_token[i].cpu().numpy().tobytes())

                if seq_hash not in unique_sequences:
                    unique_sequences[seq_hash] = {}

                # Store data for this sequence and task (only keep first occurrence)
                if task_name not in unique_sequences[seq_hash]:
                    unique_sequences[seq_hash][task_name] = {
                        "target": [
                            (
                                target[i].tolist()
                                if target[i].dim() == 0
                                else target[i].tolist()
                            )
                        ],
                        "pred": [
                            (
                                output[i].tolist()
                                if output[i].dim() == 0
                                else output[i].tolist()
                            )
                        ],
                        "ref": [ref[i]],
                    }

        return loss

    def _train_pareto_batch(
        self,
        all_preds,
        all_targets,
        valid_tasks,
        loss_fn,
        predictor,
        head_optimizers,
        epoch,
        pbar,
    ):
        """Handle Pareto training for a batch"""
        if all_preds:  # Only if we have any tasks in this batch
            # Zero all gradients
            if hasattr(self, "backbone_optimizer"):
                self.backbone_optimizer.zero_grad()
            for task_opt in head_optimizers.values():
                task_opt.zero_grad()

            # Calculate Pareto loss with predictions, targets, and backbone parameters
            loss, individual_losses = loss_fn(
                all_preds, all_targets, predictor.encoder.parameters()
            )

            # Backward pass
            loss.backward()

            # Update backbone
            if hasattr(self, "backbone_optimizer"):
                self.backbone_optimizer.step()

            # Update task-specific heads
            for task_name in valid_tasks:
                head_optimizers[task_name].step()

            # Update progress bar with task weights for Pareto mode
            losses_str = " + ".join(
                [
                    f"{name}: {loss:.4f} * {weight:.3f}"
                    for name, loss, weight in zip(
                        valid_tasks, individual_losses, loss_fn.weights
                    )
                ]
            )
            desc = f"Epoch {epoch}, Loss {loss.item():.4f} = {losses_str}"
            pbar.set_description(desc)

            return loss
        return None

    def _train_joint_batch(self, batch_loss, optimizer, epoch, pbar):
        """Handle joint training for a batch"""
        if batch_loss > 1e-6:
            batch_loss.backward()
            optimizer.step()
            optimizer.zero_grad()

        # Update progress bar
        desc = f"Epoch {epoch}, Loss {batch_loss.item():.4f}"
        pbar.set_description(desc)

        return batch_loss

    def evaluate(
        self, predictor, dataloader, loss_fn, task_losses, primary_task, fold=0
    ):
        """Evaluate the model on the given dataloader"""
        predictor.eval()

        # Initialize metric trackers for each task
        truth_preds = {}
        if self.training_config.params["training_mode"] == TrainingMode.SINGLE_TASK:
            truth_preds[primary_task] = ([], [], [])  # truths, preds, refs
        else:
            truth_preds = {task_name: ([], [], []) for task_name in task_losses.keys()}

        total_loss = 0
        num_batches = 0
        # For Pareto mode, track individual task losses
        individual_task_losses = {}

        # Track unique sequences across all batches to avoid inter-batch duplication
        global_unique_sequences = {}  # seq_hash -> {task_name: {target, pred, ref}}
        is_multitask = False

        print(f"Evaluating {len(dataloader)} batches")

        for batch_data in tqdm(dataloader):
            # Process based on training mode and dataset type
            if isinstance(batch_data, dict):  # Multi-task dataset returns dict
                is_multitask = True
                loss, batch_sequences = self._evaluate_multitask_batch(
                    batch_data, predictor, loss_fn, task_losses, None
                )

                # Merge batch sequences into global unique sequences
                for seq_hash, seq_data in batch_sequences.items():
                    if seq_hash not in global_unique_sequences:
                        global_unique_sequences[seq_hash] = {}

                    # Merge task data for this sequence
                    for task_name, task_data in seq_data.items():
                        if task_name not in global_unique_sequences[seq_hash]:
                            global_unique_sequences[seq_hash][task_name] = task_data
                        # If sequence already exists for this task, keep the first occurrence
                        # (this handles the case where same sequence appears in multiple batches)

            else:  # Single task dataset returns tuple
                loss = self._evaluate_single_task_batch(
                    batch_data, predictor, loss_fn, primary_task, truth_preds
                )
                batch_sequences = {}  # No sequences to track for single task

            if loss is not None:
                if isinstance(
                    loss, dict
                ):  # Pareto mode returns dict of individual losses
                    for task_name, task_loss in loss.items():
                        if task_name not in individual_task_losses:
                            individual_task_losses[task_name] = []
                        individual_task_losses[task_name].append(task_loss.item())
                else:  # Single loss value
                    total_loss += loss.item()
                    num_batches += 1

        # For multi-task mode, populate truth_preds from global unique sequences
        if is_multitask:  # Only for multi-task datasets
            for seq_hash, seq_data in global_unique_sequences.items():
                for task_name, task_info in seq_data.items():
                    if task_name in truth_preds:
                        truths, preds, refs = truth_preds[task_name]
                        truths.append(task_info["target"])
                        preds.append(task_info["pred"])
                        refs.append(task_info["ref"])

        # Calculate metrics
        metrics = self._calculate_metrics(truth_preds)

        # Update best metrics
        for metric_key, metric_value in metrics.items():
            if "refs" not in metric_key:
                if metric_key not in self.max_metrics:
                    self.max_metrics[metric_key] = float("-inf")
                self.max_metrics[metric_key] = max(
                    self.max_metrics[metric_key], metric_value
                )

        # Add loss information to metrics
        if self.training_config.params["training_mode"] == TrainingMode.PARETO:
            # Add individual task losses for Pareto mode
            for task_name, losses in individual_task_losses.items():
                if losses:
                    metrics[f"{task_name}_loss"] = np.mean(losses)
        else:
            # Add average loss for other modes
            if num_batches > 0:
                metrics["avg_loss"] = total_loss / num_batches

        return metrics

    def _evaluate_single_task_batch(
        self, batch_data, predictor, loss_fn, primary_task, truth_preds
    ):
        """Evaluate a single batch for single task mode"""
        with torch.no_grad():
            seq_token = batch_data[0].to(self.device)
            seq_mask = batch_data[1].to(self.device)
            target = batch_data[2].float().to(self.device)
            ref = batch_data[3]

            # Forward pass
            outputs = predictor(seq_token, seq_mask)
            output = outputs[primary_task]

            # Calculate loss
            loss = loss_fn(output, target)

            # Update metrics
            truths, preds, refs = truth_preds[primary_task]
            truths.extend(target.tolist())
            preds.extend(output.tolist())
            refs.extend(ref)

            return loss

    def _evaluate_multitask_batch(
        self, batch_data, predictor, loss_fn, task_losses, truth_preds
    ):
        """Evaluate a single batch for multi-task mode with rotating dataset support"""
        batch_loss = 0
        valid_tasks = []
        all_preds = []
        all_targets = []

        # For rotating datasets, we need to collect unique sequences and process them once
        # to avoid duplication in metric computation
        unique_sequences = {}  # seq_token_hash -> (seq_token, seq_mask, task_data_dict)

        # First pass: collect all unique sequences and their associated task data
        for task_name in task_losses.keys():
            if task_name in batch_data:
                task_data = batch_data[task_name]
                seq_token = task_data["seq_token"].to(self.device)
                seq_mask = task_data["seq_mask"].to(self.device)
                target = task_data["target"].clone().float().to(self.device)
                ref = task_data["ref"]

                # Apply data mask to filter out invalid targets
                data_mask = target != -1
                if len(data_mask.shape) != 1:
                    assert task_name == "reconstruction" and len(data_mask.shape) == 2
                    data_mask = data_mask.any(dim=1)
                if not data_mask.any():  # Skip if no valid data
                    continue

                seq_token_filtered = seq_token[data_mask]
                seq_mask_filtered = seq_mask[data_mask]
                target_filtered = target[data_mask]
                ref_filtered = [ref[i] for i in range(len(ref)) if data_mask[i]]

                # Group sequences by their tensor content to avoid duplicates
                for i in range(seq_token_filtered.shape[0]):
                    seq_hash = hash(seq_token_filtered[i].cpu().numpy().tobytes())

                    if seq_hash not in unique_sequences:
                        unique_sequences[seq_hash] = {
                            "seq_token": seq_token_filtered[i : i + 1],
                            "seq_mask": seq_mask_filtered[i : i + 1],
                            "tasks": {},
                        }

                    # Store task-specific data for this sequence
                    unique_sequences[seq_hash]["tasks"][task_name] = {
                        "target": target_filtered[i : i + 1],
                        "ref": [ref_filtered[i]],
                    }

        # Dictionary to store sequence results for global deduplication
        batch_sequence_results = {}

        # Second pass: process each unique sequence once with all its tasks
        seq_hashes = []
        seq_tokens = []
        seq_masks = []
        for seq_hash, seq_data in unique_sequences.items():
            seq_hashes.append(seq_hash)
            seq_tokens.append(seq_data["seq_token"])
            seq_masks.append(seq_data["seq_mask"])
        seq_tokens = torch.cat(seq_tokens, dim=0)
        seq_masks = torch.cat(seq_masks, dim=0)
        with torch.no_grad():
            outputs = predictor(seq_tokens, seq_masks)

        # Process each task for this sequence
        for i, seq_hash in enumerate(seq_hashes):
            # Initialize this sequence's results
            batch_sequence_results[seq_hash] = {}

            seq_data = unique_sequences[seq_hash]
            for task_name, task_info in seq_data["tasks"].items():
                task_output = outputs[task_name][i]
                target = task_info["target"]
                ref = task_info["ref"]

                # Store results for this sequence and task
                batch_sequence_results[seq_hash][task_name] = {
                    "target": target.tolist(),
                    "pred": task_output.tolist(),
                    "ref": ref,
                }

            if truth_preds is not None:
                truths, preds, refs = truth_preds[task_name]
                truths.extend(target.tolist())
                preds.extend(task_output.tolist())
                refs.extend(ref)

        return torch.tensor(0), batch_sequence_results

    def _calculate_metrics(self, truth_preds):
        """Calculate metrics for all tasks"""
        metrics = {}
        for task_name, (truths, preds, refs) in truth_preds.items():
            if truths:  # Only calculate metrics if we have data
                task_metrics = self.model_config.task_configs[task_name]["metrics"]
                for metric_name, metric_fn in task_metrics.items():
                    metrics[f"{task_name}_{metric_name}"] = metric_fn(truths, preds)

                # Store reference information for later use if needed
                metrics[f"{task_name}_refs"] = refs

        return metrics

    def train_fold(
        self,
        predictor,
        loss_fn,
        task_losses,
        primary_task,
        optimizer,
        head_optimizers,
        test_fold,
        save_prefix="model",
        plotter=None,
        output_dir=None,
    ):
        """Train a single fold with the current loss function
        
        Args:
            output_dir: Directory for outputs. If None, uses ../results and ../models
                       for backward compatibility. If provided, uses {output_dir}/results
                       and {output_dir}/models.
        """
        # Get dataloaders for this fold
        train_loader, test_loader = self.data_manager.get_fold_dataloaders(
            test_fold, self.training_config.params["batch_size"]
        )

        # Store backbone optimizer for Pareto mode
        if self.training_config.params["training_mode"] == TrainingMode.PARETO:
            self.backbone_optimizer = optimizer

        # Initialize best metrics for each task (for early stopping)
        best_metrics = {}
        for task_name, task_config in self.model_config.task_configs.items():
            for metric_name in task_config["metrics"].keys():
                best_metrics[f"{task_name}_{metric_name}"] = (
                    float("inf")
                    if self.training_config.get_metric_direction() == "minimize"
                    else float("-inf")
                )

        # Initialize CSV file for metrics
        if output_dir is not None:
            results_dir = Path(output_dir) / "results"
            models_dir = Path(output_dir) / "models"
        else:
            results_dir = Path("../results")
            models_dir = Path("../models")
        results_dir.mkdir(parents=True, exist_ok=True)
        models_dir.mkdir(parents=True, exist_ok=True)
        metrics_csv_path = str(results_dir / f"{save_prefix}_fold_{test_fold}_metrics.csv")
        csv_initialized = False

        patience = self.training_config.params.get("patience", 10)
        no_improve = 0
        best_epoch = -1

        for epoch in range(self.model_config.max_epochs):
            train_metrics = self.train_epoch(
                predictor,
                train_loader,
                loss_fn,
                task_losses,
                primary_task,
                optimizer,
                head_optimizers,
                epoch,
            )
            
            # Call on_epoch_end for datasets that support it (for dataset_size functionality)
            if hasattr(train_loader.dataset, 'on_epoch_end'):
                train_loader.dataset.on_epoch_end()
            
            print(len(test_loader))
            test_metrics = self.evaluate(
                predictor,
                test_loader,
                loss_fn,
                task_losses,
                primary_task,
                fold=test_fold,
            )

            # Save model after every epoch
            epoch_model_path = str(models_dir / f"{save_prefix}_fold_{test_fold}_epoch_{epoch}.gz")
            joblib.dump(predictor.state_dict(), epoch_model_path)

            # Combine train and test metrics for CSV
            epoch_metrics = {
                "fold": test_fold,
                "epoch": epoch,
                "model_path": epoch_model_path,
            }

            # Add train metrics with prefix
            for k, v in train_metrics.items():
                if "refs" not in k:
                    epoch_metrics[f"train_{k}"] = v

            # Add test metrics with prefix
            for k, v in test_metrics.items():
                if "refs" not in k:
                    epoch_metrics[f"test_{k}"] = v

            # Write metrics to CSV immediately
            epoch_df = pl.DataFrame([epoch_metrics])
            if not csv_initialized:
                # Create new CSV file with headers
                with open(metrics_csv_path, "w") as f:
                    epoch_df.write_csv(f)
                csv_initialized = True
                print(f"Created metrics file: {metrics_csv_path}")
            else:
                # Append to existing CSV file
                with open(metrics_csv_path, "a") as f:
                    epoch_df.write_csv(f, include_header=False)

            # Print metrics
            print(f"Epoch {epoch}")
            for k, v in train_metrics.items():
                if "refs" in k:
                    continue
                print(f"Train {k}: {v:.4f}")
            for k, v in test_metrics.items():
                if "refs" in k:
                    continue
                print(f"Test {k}: {v:.4f}")

            # Update real-time plot if enabled
            if plotter:
                plotter.update(test_fold, epoch, train_metrics, test_metrics)

            # Check for improvement (for early stopping)
            improved = False

            # In single task mode, only monitor primary task
            if self.training_config.params["training_mode"] == TrainingMode.SINGLE_TASK:
                primary_metric = next(
                    iter(self.model_config.task_configs[primary_task]["metrics"].keys())
                )
                metric_key = f"{primary_task}_{primary_metric}"
                improvement_direction = self.training_config.get_metric_direction()
                if (
                    improvement_direction == "maximize"
                    and test_metrics[metric_key] > best_metrics[metric_key]
                ) or (
                    improvement_direction == "minimize"
                    and test_metrics[metric_key] < best_metrics[metric_key]
                ):
                    print(
                        f"Improved {metric_key} from {best_metrics[metric_key]} to {test_metrics[metric_key]}"
                    )
                    improved = True
                    best_metrics[metric_key] = test_metrics[metric_key]
                    best_epoch = epoch
            else:
                # For multi-task modes, monitor the specified result metric
                result_metric = self.training_config.params["result"]
                improvement_direction = self.training_config.get_metric_direction()
                if (
                    improvement_direction == "maximize"
                    and test_metrics[result_metric] > best_metrics[result_metric]
                ) or (
                    improvement_direction == "minimize"
                    and test_metrics[result_metric] < best_metrics[result_metric]
                ):
                    print(
                        f"Improved {result_metric} from {best_metrics[result_metric]} to {test_metrics[result_metric]}"
                    )
                    improved = True
                    best_metrics[result_metric] = test_metrics[result_metric]
                    best_epoch = epoch

            # Early stopping
            if improved:
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    print(f"Early stopping after {epoch} epochs")
                    break

        # Add best epoch information to final metrics
        best_metrics["best_epoch"] = best_epoch
        best_metrics["best_model_path"] = (
            f"{save_prefix}_fold_{test_fold}_epoch_{best_epoch}.gz"
        )

        print(f"Training completed. Metrics saved to {metrics_csv_path}")

        return best_metrics, metrics_csv_path

    def infer(
        self,
        predictor,
        data_path,
        model_paths,
        output_path=None,
        save_embeddings=False,
        quantize=False,
        umap_models=[],
    ):
        """Run inference on new data using the provided model paths"""
        # Set up output path
        if output_path is None:
            base_path = data_path.rsplit(".", 1)[0]
            output_path = f"{base_path}_predictions.csv"

        # Load the data
        df = pl.read_csv(data_path, comment_prefix="#")
        sequences = df["seq"].to_list()

        # Initialize predictions dictionary
        predictions = {"sequence": sequences}

        # Create inference dataloader
        dataloader = self.data_manager.get_inference_dataloader(
            data_path, self.training_config.params["batch_size"]
        )

        # Run inference for each model
        embedding_dict = {}
        using_umap = True
        if len(umap_models) == 0:
            umap_models = [None] * len(model_paths)
            using_umap = False
        else:
            assert len(umap_models) == len(model_paths)
        cache_f = open(f"{output_path.rsplit('.', 1)[0]}_cache.csv", "w")
        cache_f.write(f"# model_paths: {','.join(model_paths)}\n")
        cache_f.write("seq,model_idx,sa,kcat/Km\n")
        for model_idx, model_path in enumerate(model_paths):
            print(f"Processing model {model_idx + 1}/{len(model_paths)}: {model_path}")

            # Load model
            if model_path is not None and os.path.exists(model_path):
                predictor.load_state_dict(joblib.load(model_path))
            predictor.eval()

            if quantize:
                qconfig = torch.quantization.get_default_qconfig("fbgemm")
                predictor.qconfig = qconfig
                predictor = torch.quantization.quantize_dynamic(
                    predictor,
                    {torch.nn.Linear, torch.nn.MultiheadAttention},
                    dtype=torch.qint8,
                )

            # Initialize predictions for this model
            for task_name in self.model_config.task_configs.keys():
                predictions[f"model_{model_idx}_{task_name}"] = [None] * len(sequences)

            # Run inference
            embeddings = []
            with torch.no_grad():
                for batch in tqdm(dataloader, desc=f"Model {model_idx + 1}"):
                    seq_token, seq_mask, indices = (
                        batch[0].to(self.device),
                        batch[1].to(self.device),
                        batch[2],
                    )

                    # Forward pass
                    if save_embeddings:
                        outputs, embedding = predictor(
                            seq_token, seq_mask, return_output=True
                        )
                        if umap_models[model_idx] is not None:
                            embedding = umap_models[model_idx].transform(
                                embedding.flatten(start_dim=1).cpu().numpy()
                            )
                            embedding = torch.tensor(embedding)
                        embeddings.append(embedding)
                    else:
                        outputs = predictor(seq_token, seq_mask)

                    # Process predictions for each task
                    for task_name in self.model_config.task_configs.keys():
                        output = outputs[task_name]

                        # Handle reconstruction tasks specially
                        if "recon" in task_name:
                            # Calculate cross entropy loss as the prediction
                            target_seq = seq_token
                            output_flat = output.view(-1, output.size(-1))
                            target_flat = target_seq.view(-1)

                            ce_loss = torch.nn.functional.cross_entropy(
                                output_flat, target_flat, reduction="none"
                            ).view(output.size(0), -1)

                            preds = ce_loss.mean(dim=1).cpu().numpy()
                        else:
                            # For other tasks, keep raw values
                            preds = output.cpu().numpy()

                        # Store predictions using indices
                        for i, pred in enumerate(preds):
                            idx = indices[i].item()
                            predictions[f"model_{model_idx}_{task_name}"][idx] = float(
                                pred
                            )

            if save_embeddings:
                embedding_dict[f"model_{model_idx}"] = torch.cat(
                    embeddings, dim=0
                ).cpu()

            # Write cache with available task predictions
            task_keys = list(self.model_config.task_configs.keys())
            sa_key = f"model_{model_idx}_sa"
            kcat_key = f"model_{model_idx}_kcat/Km"
            
            sa_preds = predictions.get(sa_key, [None] * len(sequences))
            kcatKm_preds = predictions.get(kcat_key, [None] * len(sequences))
            
            for seq, sa, kcatKm in zip(sequences, sa_preds, kcatKm_preds):
                sa_val = f"{sa:.4f}" if sa is not None else ""
                kcat_val = f"{kcatKm:.4f}" if kcatKm is not None else ""
                cache_f.write(f"{seq},{model_idx},{sa_val},{kcat_val}\n")
        cache_f.close()

        if using_umap:
            for model_id, embedding in embedding_dict.items():
                predictions[f"{model_id}_umap_x"] = []
                predictions[f"{model_id}_umap_y"] = []
                for i in range(len(embedding)):
                    predictions[f"{model_id}_umap_x"].append(embedding[i, 0])
                    predictions[f"{model_id}_umap_y"].append(embedding[i, 1])

        # Create and save DataFrame
        predictions_df = pl.DataFrame(predictions)
        predictions_df.write_csv(output_path)
        print(f"Predictions saved to {output_path}")

        if save_embeddings:
            joblib.dump(
                embedding_dict, f"{output_path.rsplit('.', 1)[0]}_embeddings.gz"
            )
            return predictions_df, embedding_dict

        return predictions_df, None
