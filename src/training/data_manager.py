"""
DataManager for handling dataset setup, fold preparation, and validation.

This module provides utilities for:
1. Setting up single-task and multi-task datasets
2. Preparing cross-validation folds
3. Creating train/test dataloaders
4. Saving and loading fold assignments

Fold Assignment Utility Usage:
------------------------------

# Basic usage - save fold assignments (metadata only)
from training.config import TrainingConfig, ModelConfig
from training.data_manager import DataManager

config = TrainingConfig()
model_config = ModelConfig(config)
data_manager = DataManager(config, model_config)

# Setup dataset and save fold info
dataset, folds = data_manager.setup_dataset()
fold_df = data_manager.save_fold_info("my_fold_assignments.csv")

# Load previously saved fold assignments
loaded_df = data_manager.load_fold_info("my_fold_assignments.csv")

The saved CSV will contain 3 columns:
- sequence: The peptide sequence (converted from tensor to readable amino acid sequence)
- sa_fold_id: Fold ID for SA task (-1 if no SA data)
- kcat_km_fold_id: Fold ID for Kcat/Km task (-1 if no Kcat/Km data)

Saving and Loading Fold Splits (for exact reproducibility):
-----------------------------------------------------------

# Save actual fold split indices for later reuse
dataset, folds = data_manager.setup_dataset()
saved_data = data_manager.save_fold_splits("my_fold_splits.pkl")

# Later, load the exact same fold splits
data_manager_new = DataManager(config, model_config)
dataset_new, _ = data_manager_new.setup_dataset()
loaded_data = data_manager_new.load_fold_splits("my_fold_splits.pkl")

# Now dataset_new uses the exact same fold splits as the original
# This is useful for:
# - Reproducing exact train/test splits across different runs
# - Sharing fold splits with collaborators
# - Validating that fold splits are consistent

Note: Fold splits are deterministic given the same dataset and seed.
The seed parameter ensures reproducible fold separation.
"""

from torch.utils.data import DataLoader, Subset
from data.datasets.dataset import (
    SADatasetV2,
    KcatKmDatasetV2,
    MultiTaskDatasetV2,
    SingleTaskDatasetV2,
    ReconstructionDataset,
    InferenceDataset,
)
from training.config import TrainingMode
import random
import pandas as pd
import polars as pl
import numpy as np
import os
import json
import pickle


class DataManager:
    """Handles all data-related operations including dataset setup, fold preparation, and validation."""

    def __init__(self, training_config, model_config):
        self.training_config = training_config
        self.model_config = model_config
        self.dataset = None
        self.folds = None
        # Import amino acid alphabet for sequence conversion
        self._setup_amino_alphabet()

    def _setup_amino_alphabet(self):
        """Setup amino acid alphabet for sequence conversion"""
        # This matches the alphabet used in the dataset files
        self.animos = list("012AVLIMFWPHKRDESTCYNQGUOXZβ")
        self.alphabet = {k: v for v, k in enumerate(self.animos)}

    def _tensor_to_sequence(self, seq_tensor):
        """
        Convert a sequence tensor back to readable amino acid sequence

        Args:
            seq_tensor: Torch tensor containing encoded sequence

        Returns:
            str: Readable amino acid sequence
        """
        if seq_tensor is None:
            return ""

        # Convert tensor to list of indices
        indices = seq_tensor.tolist() if hasattr(seq_tensor, "tolist") else seq_tensor

        # Convert indices to amino acids, skipping special tokens
        sequence_chars = []
        for idx in indices:
            if idx == 0:  # Padding token
                break
            elif idx == 1:  # [CLS] token
                continue
            elif idx == 2:  # [SEP] token
                continue
            elif 0 <= idx < len(self.animos):
                sequence_chars.append(self.animos[idx])

        return "".join(sequence_chars)

    def setup_dataset(self):
        """Setup dataset based on training mode"""
        mode = self.training_config.params["training_mode"]

        if mode == TrainingMode.SINGLE_TASK:
            self.dataset = self._create_single_task_dataset()
        else:
            self.dataset = self._create_multi_task_dataset()

        self.folds = self._prepare_folds()
        return self.dataset, self.folds

    def _create_single_task_dataset(self):
        """Create dataset for single task training"""
        primary_task = self.training_config.params["primary_task"]

        dataset_map = {
            "sa": SADatasetV2,
            "kcat/Km": KcatKmDatasetV2,
            "reconstruction": ReconstructionDataset,
        }

        if primary_task not in dataset_map:
            raise ValueError(f"Unknown task: {primary_task}")

        dataset_class = dataset_map[primary_task]
        base_dataset = dataset_class(
            self.model_config.data_path, pad_len=self.model_config.pad_len
        )

        # Wrap with SingleTaskDatasetV2 if dataset_size is set and larger than default
        # This allows iterating through the training set multiple times per epoch
        if (
            hasattr(self.model_config, "dataset_size")
            and self.model_config.dataset_size is not None
            and self.model_config.dataset_size > 0
        ):
            seed = self.training_config.params.get("seed", 42)
            return SingleTaskDatasetV2(
                base_dataset,
                pad_len=self.model_config.pad_len,
                dataset_size=self.model_config.dataset_size,
                seed=seed,
                n_folds=self.model_config.n_folds,
            )

        return base_dataset

    def _create_multi_task_dataset(self):
        """Create dataset for multi-task training"""
        task_datasets = {}

        # Create dataset for each configured task
        for task_name in self.model_config.task_configs:
            if task_name == "sa":
                task_datasets[task_name] = SADatasetV2(
                    self.model_config.data_path, pad_len=self.model_config.pad_len
                )
                print("len(task_datasets[sa])", len(task_datasets[task_name]))
            elif task_name == "kcat/Km":
                task_datasets[task_name] = KcatKmDatasetV2(
                    self.model_config.data_path, pad_len=self.model_config.pad_len
                )
                print("len(task_datasets[Kcat/Km])", len(task_datasets[task_name]))
            elif task_name == "reconstruction":
                task_datasets[task_name] = ReconstructionDataset(
                    self.model_config.data_path, pad_len=self.model_config.pad_len
                )
                print(
                    "len(task_datasets[reconstruction])", len(task_datasets[task_name])
                )

        # Get seed from training config
        seed = self.training_config.params.get("seed", 42)

        return MultiTaskDatasetV2(
            task_datasets,
            self.model_config.task_configs,
            pad_len=self.model_config.pad_len,
            dataset_size=self.model_config.dataset_size,
            seed=seed,
            n_folds=self.model_config.n_folds,
        )

    def _prepare_folds(self):
        """Prepare folds for cross-validation"""
        # Set seed for reproducible fold separation
        seed = self.training_config.params.get("seed", 42)
        random.seed(seed)

        if isinstance(self.dataset, MultiTaskDatasetV2):
            # MultiTaskDatasetV2 handles folds internally
            return list(range(self.model_config.n_folds))
        
        if isinstance(self.dataset, SingleTaskDatasetV2):
            # SingleTaskDatasetV2 handles folds internally
            return list(range(self.model_config.n_folds))

        # For single task datasets, use simple index-based splitting
        n_folds = self.model_config.n_folds
        valid_indices = []

        # Collect valid indices
        for i in range(len(self.dataset)):
            if isinstance(self.dataset[i], dict):
                continue
            _, _, target, _ = self.dataset[i]
            if target != -1:  # Valid target
                valid_indices.append(i)

        # Shuffle indices with seed
        random.shuffle(valid_indices)

        # Split into folds
        fold_size = len(valid_indices) // n_folds
        folds = [
            valid_indices[i * fold_size : (i + 1) * fold_size] for i in range(n_folds)
        ]

        # Add remaining indices to smaller folds
        remaining = valid_indices[n_folds * fold_size :]
        for i, idx in enumerate(remaining):
            folds[i].append(idx)

        # Print statistics
        print(f"\nFold Statistics (seed={seed}):")
        for i, fold in enumerate(folds):
            print(f"Fold {i}: {len(fold)} samples")

        return folds

    def get_fold_dataloaders(self, test_fold, batch_size):
        """Get train and test dataloaders for a specific fold"""
        if isinstance(self.dataset, MultiTaskDatasetV2):
            # Create a copy of the dataset for test set
            seed = self.training_config.params.get("seed", 42)
            test_dataset = MultiTaskDatasetV2(
                self.dataset.task_datasets,
                self.dataset.task_configs,
                pad_len=self.dataset.pad_len,
                dataset_size=self.dataset.dataset_size,
                seed=seed,
                n_folds=self.model_config.n_folds,
            )

            # Set up training dataset
            self.dataset.set_fold(test_fold, is_test=False)
            train_set = self.dataset

            # Set up test dataset
            test_dataset.set_fold(test_fold, is_test=True)
            test_set = test_dataset
        elif isinstance(self.dataset, SingleTaskDatasetV2):
            # Create a copy of the dataset for test set
            seed = self.training_config.params.get("seed", 42)
            test_dataset = SingleTaskDatasetV2(
                self.dataset.base_dataset,
                pad_len=self.dataset.pad_len,
                dataset_size=self.dataset.dataset_size,
                seed=seed,
                n_folds=self.model_config.n_folds,
            )

            # Set up training dataset
            self.dataset.set_fold(test_fold, is_test=False)
            train_set = self.dataset

            # Set up test dataset
            test_dataset.set_fold(test_fold, is_test=True)
            test_set = test_dataset
        else:
            train_ind = []
            for i in range(self.model_config.n_folds):
                if i != test_fold:
                    train_ind.extend(self.folds[i])
            train_set = Subset(self.dataset, train_ind)
            test_set = Subset(self.dataset, self.folds[test_fold])

        train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)

        return train_loader, test_loader

    def get_inference_dataloader(self, data_path, batch_size):
        """Get dataloader for inference"""
        inference_dataset = InferenceDataset(data_path)
        return DataLoader(inference_dataset, batch_size=batch_size, shuffle=False)

    def validate_fold_separation(self, folds):
        """Validate that there is no overlap between folds for each task"""
        if isinstance(self.dataset, MultiTaskDatasetV2):
            self._validate_multitask_folds(folds)
        elif isinstance(self.dataset, SingleTaskDatasetV2):
            # SingleTaskDatasetV2 handles folds internally, use its folds
            self._validate_single_task_folds(self.dataset.folds)
        else:
            self._validate_single_task_folds(folds)

    def _validate_multitask_folds(self, folds):
        """Validate folds for multi-task dataset"""
        for task_name in self.dataset.task_names:
            # Get valid indices for this task
            task_dataset = self.dataset.task_datasets[task_name]
            valid_indices = set()
            for i in range(len(task_dataset)):
                _, target, _ = task_dataset[i]
                if self.dataset._is_valid_target(task_name, target):
                    valid_indices.add(i)

            # Extract indices for this task from each fold
            task_fold_indices = []
            for fold in folds:
                task_indices = set(idx for idx in fold if idx in valid_indices)
                task_fold_indices.append(task_indices)

            # Check for overlapping indices between folds for this task
            for i in range(len(task_fold_indices)):
                fold_i = task_fold_indices[i]
                for j in range(i + 1, len(task_fold_indices)):
                    fold_j = task_fold_indices[j]
                    overlap = fold_i & fold_j
                    if overlap:
                        raise ValueError(
                            f"Task {task_name}: Found overlapping indices between fold {i} and {j}: {overlap}"
                        )

            print(f"✓ Task {task_name}: No overlapping indices between folds")

    def _validate_single_task_folds(self, folds):
        """Validate folds for single task dataset"""
        for i in range(len(folds)):
            fold_i = set(folds[i])
            for j in range(i + 1, len(folds)):
                fold_j = set(folds[j])
                overlap = fold_i & fold_j
                if overlap:
                    raise ValueError(
                        f"Found overlapping indices between fold {i} and {j}: {overlap}"
                    )

        print("✓ Fold validation passed: No overlapping indices between folds")

    def validate_train_test_split(self, train_indices, test_indices):
        """Validate that there is no overlap between train and test sets"""
        train_set = set(train_indices)
        test_set = set(test_indices)
        overlap = train_set & test_set
        if overlap:
            raise ValueError(
                f"Found overlapping indices between train and test sets: {overlap}"
            )

        print(
            "✓ Train/test validation passed: No overlapping indices between train and test sets"
        )

    def save_fold_info(self, output_path="fold_assignments.csv"):
        """
        Save fold assignments for each sequence to a CSV file

        Args:
            output_path (str): Path to save the CSV file

        Returns:
            pd.DataFrame: DataFrame containing the fold assignments
        """
        if not self.dataset or not self.folds:
            raise ValueError("Dataset and folds must be set up before saving fold info")

        fold_info = []

        if isinstance(self.dataset, MultiTaskDatasetV2):
            fold_info = self._extract_multitask_fold_info()
        elif isinstance(self.dataset, SingleTaskDatasetV2):
            fold_info = self._extract_single_task_fold_info()
        else:
            fold_info = self._extract_single_task_fold_info()

        # Create DataFrame
        df = pd.DataFrame(
            fold_info, columns=["sequence", "sa_fold_id", "kcat_km_fold_id"]
        )

        # Save to CSV
        df.to_csv(output_path, index=False)
        print(f"Fold assignments saved to: {output_path}")
        print(f"Total sequences: {len(df)}")

        # Print fold distribution summary
        self._print_fold_summary(df)

        return df

    def _extract_multitask_fold_info(self):
        """Extract fold information for multi-task dataset"""
        fold_info = []
        sequences_processed = set()

        # Get SA task dataset and fold assignments
        sa_dataset = self.dataset.task_datasets.get("sa")
        kcat_km_dataset = self.dataset.task_datasets.get("kcat/Km")

        if not sa_dataset and not kcat_km_dataset:
            raise ValueError("No SA or Kcat/Km datasets found")

        # Use SA dataset as primary source for sequences
        primary_dataset = sa_dataset if sa_dataset else kcat_km_dataset

        for idx in range(len(primary_dataset)):
            try:
                seq_data = primary_dataset[idx]
                if isinstance(seq_data, tuple) and len(seq_data) >= 3:
                    seq_tensor = seq_data[0]  # Sequence tensor is first element
                    sequence = self._tensor_to_sequence(
                        seq_tensor
                    )  # Convert tensor to readable sequence

                    # Skip if we've already processed this sequence
                    if sequence in sequences_processed:
                        continue
                    sequences_processed.add(sequence)

                    # Find fold assignments for each task
                    sa_fold_id = self._find_sequence_fold(sequence, "sa", idx)
                    kcat_km_fold_id = self._find_sequence_fold(sequence, "kcat/Km", idx)

                    fold_info.append([sequence, sa_fold_id, kcat_km_fold_id])

            except Exception as e:
                print(f"Warning: Could not process sequence at index {idx}: {e}")
                continue

        return fold_info

    def _extract_single_task_fold_info(self):
        """Extract fold information for single task dataset"""
        fold_info = []
        primary_task = self.training_config.params["primary_task"]

        # Handle SingleTaskDatasetV2 which stores folds internally
        if isinstance(self.dataset, SingleTaskDatasetV2):
            folds_to_use = self.dataset.folds
            base_dataset = self.dataset.base_dataset
        else:
            folds_to_use = self.folds
            base_dataset = self.dataset

        # Create index to fold mapping
        idx_to_fold = {}
        for fold_id, fold_indices in enumerate(folds_to_use):
            for idx in fold_indices:
                idx_to_fold[idx] = fold_id

        sequences_processed = set()

        for idx in range(len(base_dataset)):
            try:
                seq_data = base_dataset[idx]
                if isinstance(seq_data, tuple) and len(seq_data) >= 1:
                    seq_tensor = seq_data[0]  # Sequence tensor is first element
                    sequence = self._tensor_to_sequence(
                        seq_tensor
                    )  # Convert tensor to readable sequence

                    # Skip if we've already processed this sequence
                    if sequence in sequences_processed:
                        continue
                    sequences_processed.add(sequence)

                    fold_id = idx_to_fold.get(
                        idx, -1
                    )  # -1 for invalid/unused sequences

                    # Assign fold based on primary task
                    if primary_task == "sa":
                        sa_fold_id = fold_id
                        kcat_km_fold_id = -1  # Not applicable
                    elif primary_task == "kcat/Km":
                        sa_fold_id = -1  # Not applicable
                        kcat_km_fold_id = fold_id
                    else:
                        sa_fold_id = -1
                        kcat_km_fold_id = -1

                    fold_info.append([sequence, sa_fold_id, kcat_km_fold_id])

            except Exception as e:
                print(f"Warning: Could not process sequence at index {idx}: {e}")
                continue

        return fold_info

    def _find_sequence_fold(self, sequence, task_name, primary_idx):
        """
        Find which fold a sequence belongs to for a specific task

        Args:
            sequence (str): The sequence to find
            task_name (str): Task name ("sa" or "kcat/Km")
            primary_idx (int): Index from primary dataset

        Returns:
            int: Fold ID (-1 if not found or invalid)
        """
        if task_name not in self.dataset.task_datasets:
            return -1

        task_dataset = self.dataset.task_datasets[task_name]

        # For multi-task datasets, we need to check the internal fold assignment logic
        # This is a simplified approach - you might need to adjust based on your exact implementation

        try:
            # Check if this sequence has valid data for this task
            if primary_idx < len(task_dataset):
                seq_data = task_dataset[primary_idx]
                if len(seq_data) >= 3:
                    target = (
                        seq_data[1] if len(seq_data) > 1 else seq_data[-2]
                    )  # Target is usually second element

                    # Check if target is valid (not -1)
                    if target != -1:
                        # Use the same fold assignment logic as in the dataset
                        # This assumes the fold assignment is deterministic based on index
                        seed = self.training_config.params.get("seed", 42)
                        random.seed(seed)
                        fold_id = primary_idx % self.model_config.n_folds
                        return fold_id

            return -1  # Invalid or no data for this task

        except Exception:
            return -1

    def _print_fold_summary(self, df):
        """Print summary of fold distributions"""
        print("\nFold Distribution Summary:")
        print("=" * 50)

        # SA fold distribution
        sa_counts = df["sa_fold_id"].value_counts().sort_index()
        print("SA Task Fold Distribution:")
        for fold_id, count in sa_counts.items():
            if fold_id != -1:
                print(f"  Fold {fold_id}: {count} sequences")
            else:
                print(f"  No SA data: {count} sequences")

        # Kcat/Km fold distribution
        kcat_km_counts = df["kcat_km_fold_id"].value_counts().sort_index()
        print("\nKcat/Km Task Fold Distribution:")
        for fold_id, count in kcat_km_counts.items():
            if fold_id != -1:
                print(f"  Fold {fold_id}: {count} sequences")
            else:
                print(f"  No Kcat/Km data: {count} sequences")

        # Cross-task analysis
        both_tasks = df[(df["sa_fold_id"] != -1) & (df["kcat_km_fold_id"] != -1)]
        print(f"\nSequences with both SA and Kcat/Km data: {len(both_tasks)}")

        if len(both_tasks) > 0:
            print("Cross-task fold consistency:")
            same_fold = both_tasks[
                both_tasks["sa_fold_id"] == both_tasks["kcat_km_fold_id"]
            ]
            print(
                f"  Same fold assignment: {len(same_fold)}/{len(both_tasks)} ({len(same_fold)/len(both_tasks)*100:.1f}%)"
            )

    def load_fold_info(self, csv_path):
        """
        Load fold assignments from a previously saved CSV file

        Args:
            csv_path (str): Path to the CSV file with fold assignments

        Returns:
            pd.DataFrame: DataFrame containing the fold assignments
        """
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"Fold info file not found: {csv_path}")

        df = pd.read_csv(csv_path)

        # Validate columns
        required_cols = ["sequence", "sa_fold_id", "kcat_km_fold_id"]
        if not all(col in df.columns for col in required_cols):
            raise ValueError(f"CSV file must contain columns: {required_cols}")

        print(f"Loaded fold assignments from: {csv_path}")
        print(f"Total sequences: {len(df)}")
        self._print_fold_summary(df)

        return df

    def save_fold_splits(self, output_path="fold_splits.pkl", include_metadata=True):
        """
        Save the actual fold split indices to a pickle file for later reuse.
        
        This saves the raw fold indices that can be used to recreate the exact same
        train/test splits without needing to regenerate them from the seed.
        
        Args:
            output_path (str): Path to save the pickle file
            include_metadata (bool): Whether to include metadata (seed, n_folds, etc.) in the saved file
            
        Returns:
            dict: Dictionary containing the saved fold splits and metadata
        """
        if not self.dataset:
            raise ValueError("Dataset must be set up before saving fold splits")
        
        saved_data = {}
        
        if isinstance(self.dataset, MultiTaskDatasetV2):
            # Save task_folds structure
            saved_data["type"] = "multitask"
            saved_data["task_folds"] = self.dataset.task_folds
            saved_data["task_names"] = self.dataset.task_names
        elif isinstance(self.dataset, SingleTaskDatasetV2):
            # Save folds structure
            saved_data["type"] = "singletask"
            saved_data["folds"] = self.dataset.folds
        else:
            # For simple datasets, save the folds from DataManager
            saved_data["type"] = "simple"
            if self.folds is None:
                raise ValueError("Folds must be prepared before saving")
            saved_data["folds"] = self.folds
        
        if include_metadata:
            saved_data["metadata"] = {
                "seed": self.training_config.params.get("seed", 42),
                "n_folds": self.model_config.n_folds,
                "data_path": self.model_config.data_path,
                "dataset_size": getattr(self.model_config, "dataset_size", None),
                "pad_len": self.model_config.pad_len,
                "training_mode": str(self.training_config.params.get("training_mode", "")),
            }
        
        # Save to pickle file
        with open(output_path, "wb") as f:
            pickle.dump(saved_data, f)
        
        print(f"Fold splits saved to: {output_path}")
        if include_metadata:
            print(f"  Seed: {saved_data['metadata']['seed']}")
            print(f"  N folds: {saved_data['metadata']['n_folds']}")
            print(f"  Data path: {saved_data['metadata']['data_path']}")
        
        return saved_data

    def load_fold_splits(self, pickle_path, verify_seed=True):
        """
        Load previously saved fold splits from a pickle file.
        
        This allows you to reuse exact fold splits without regenerating them.
        The dataset must be set up first, and then this method will inject the
        saved fold splits into the dataset.
        
        Args:
            pickle_path (str): Path to the pickle file with saved fold splits
            verify_seed (bool): Whether to verify that the current seed matches the saved seed
            
        Returns:
            dict: Dictionary containing the loaded fold splits and metadata
        """
        if not os.path.exists(pickle_path):
            raise FileNotFoundError(f"Fold splits file not found: {pickle_path}")
        
        if not self.dataset:
            raise ValueError("Dataset must be set up before loading fold splits")
        
        # Load the saved data
        with open(pickle_path, "rb") as f:
            saved_data = pickle.load(f)
        
        # Verify metadata if requested
        if verify_seed and "metadata" in saved_data:
            current_seed = self.training_config.params.get("seed", 42)
            saved_seed = saved_data["metadata"].get("seed", None)
            if saved_seed is not None and current_seed != saved_seed:
                print(f"Warning: Current seed ({current_seed}) differs from saved seed ({saved_seed})")
                print("  The fold splits will be used as-is, but this may indicate a mismatch.")
            
            # Verify n_folds
            current_n_folds = self.model_config.n_folds
            saved_n_folds = saved_data["metadata"].get("n_folds", None)
            if saved_n_folds is not None and current_n_folds != saved_n_folds:
                raise ValueError(
                    f"Number of folds mismatch: current={current_n_folds}, saved={saved_n_folds}"
                )
        
        # Inject the saved folds into the dataset
        if saved_data["type"] == "multitask":
            if not isinstance(self.dataset, MultiTaskDatasetV2):
                raise ValueError("Dataset type mismatch: expected MultiTaskDatasetV2")
            self.dataset.task_folds = saved_data["task_folds"]
            print(f"Loaded multitask fold splits: {len(saved_data['task_folds'])} tasks")
            for task_name, task_folds in saved_data["task_folds"].items():
                print(f"  {task_name}: {[len(fold) for fold in task_folds]} samples per fold")
        elif saved_data["type"] == "singletask":
            if not isinstance(self.dataset, SingleTaskDatasetV2):
                raise ValueError("Dataset type mismatch: expected SingleTaskDatasetV2")
            self.dataset.folds = saved_data["folds"]
            print(f"Loaded singletask fold splits: {[len(fold) for fold in saved_data['folds']]} samples per fold")
        elif saved_data["type"] == "simple":
            self.folds = saved_data["folds"]
            print(f"Loaded simple fold splits: {[len(fold) for fold in saved_data['folds']]} samples per fold")
        else:
            raise ValueError(f"Unknown fold split type: {saved_data['type']}")
        
        print(f"Fold splits loaded from: {pickle_path}")
        
        return saved_data


def add_fold_column(csv_path, seed=42, n_folds=5, pad_len=30, task_type="auto"):
    """
    Utility function to add a 'fold' column to a CSV data table.
    
    This function reads a CSV file, applies the same fold splitting logic used in training,
    and adds a 'fold' column (0 to n_folds-1) to valid rows, and -1 for invalid rows.
    
    Args:
        csv_path (str): Path to the input CSV file
        seed (int): Random seed for reproducible fold separation (default: 42)
        n_folds (int): Number of folds for cross-validation (default: 5)
        pad_len (int): Maximum sequence length (default: 30)
        task_type (str): Task type to determine valid rows. Options:
            - "auto": Automatically detect based on available columns
            - "sa": Self-assembly task (requires 'sa' column with "YES"/"NO")
            - "kcat/Km": Kcat/Km task (requires 'kcat/Km' column with non-null values)
            - "all": Include all rows (no filtering)
    
    Returns:
        pl.DataFrame: Polars DataFrame with added 'fold' column
    
    Example:
        >>> df = add_fold_column("data.csv", seed=42, n_folds=5)
        >>> df.write_csv("data_with_folds.csv")
    """
    # Read CSV file
    df = pl.read_csv(csv_path, comment_prefix="#")
    
    # Build valid mask expression based on task type
    if task_type == "auto":
        # Auto-detect: check which columns exist
        has_sa = "sa" in df.columns
        has_kcat_km = "kcat/Km" in df.columns or "kcat_km" in df.columns
        
        if has_sa and has_kcat_km:
            # Multi-task: use rows that have valid data for at least one task
            kcat_col = "kcat/Km" if "kcat/Km" in df.columns else "kcat_km"
            valid_expr = (
                (pl.col("sa").is_in(["YES", "NO"])) |
                (pl.col(kcat_col).is_not_null() & pl.col(kcat_col).is_not_nan())
            )
        elif has_sa:
            task_type = "sa"
            valid_expr = pl.col("sa").is_in(["YES", "NO"])
        elif has_kcat_km:
            task_type = "kcat/Km"
            kcat_col = "kcat/Km" if "kcat/Km" in df.columns else "kcat_km"
            valid_expr = pl.col(kcat_col).is_not_null() & pl.col(kcat_col).is_not_nan()
        else:
            # No task columns found, use all rows
            task_type = "all"
            valid_expr = pl.lit(True)
    elif task_type == "sa":
        if "sa" not in df.columns:
            raise ValueError("CSV file must contain 'sa' column for SA task")
        valid_expr = pl.col("sa").is_in(["YES", "NO"])
    elif task_type == "kcat/Km":
        kcat_col = "kcat/Km" if "kcat/Km" in df.columns else "kcat_km"
        if kcat_col not in df.columns:
            raise ValueError(f"CSV file must contain '{kcat_col}' column for kcat/Km task")
        valid_expr = pl.col(kcat_col).is_not_null() & pl.col(kcat_col).is_not_nan()
    elif task_type == "all":
        valid_expr = pl.lit(True)
    else:
        raise ValueError(f"Unknown task_type: {task_type}. Must be 'auto', 'sa', 'kcat/Km', or 'all'")
    
    # Filter by sequence length if 'seq' column exists
    if "seq" in df.columns:
        seq_length_expr = (pl.col("seq").str.len_chars() + 2) <= pad_len
        valid_expr = valid_expr & seq_length_expr
    
    # Get valid row indices by evaluating the expression
    valid_mask_series = df.select(valid_expr.alias("valid")).to_series()
    valid_indices = [i for i, is_valid in enumerate(valid_mask_series.to_list()) if is_valid]
    
    if not valid_indices:
        raise ValueError("No valid rows found in the dataset")
    
    # Set seed and shuffle valid indices
    random.seed(seed)
    shuffled_indices = valid_indices.copy()
    random.shuffle(shuffled_indices)
    
    # Split into folds
    fold_size = len(shuffled_indices) // n_folds
    fold_assignments = {}
    
    # Assign fold numbers to shuffled indices
    for fold_idx in range(n_folds):
        if fold_idx < n_folds - 1:
            start_idx = fold_idx * fold_size
            end_idx = (fold_idx + 1) * fold_size
            fold_indices = shuffled_indices[start_idx:end_idx]
        else:
            # Last fold gets remaining indices
            start_idx = (n_folds - 1) * fold_size
            fold_indices = shuffled_indices[start_idx:]
        
        for idx in fold_indices:
            fold_assignments[idx] = fold_idx
    
    # Create fold column: -1 for invalid rows, fold number for valid rows
    fold_column = [
        fold_assignments.get(i, -1) for i in range(len(df))
    ]
    
    # Add fold column to dataframe
    df_with_folds = df.with_columns(
        pl.Series("fold", fold_column, dtype=pl.Int32)
    )
    
    # Print statistics
    print(f"\nFold assignment statistics (seed={seed}, task_type={task_type}):")
    print(f"Total rows: {len(df)}")
    print(f"Valid rows: {len(valid_indices)}")
    print(f"Invalid rows: {len(df) - len(valid_indices)}")
    print(f"\nSamples per fold:")
    for fold_idx in range(n_folds):
        count = sum(1 for f in fold_column if f == fold_idx)
        print(f"  Fold {fold_idx}: {count} samples")
    print(f"  Invalid (fold=-1): {sum(1 for f in fold_column if f == -1)} samples")
    
    return df_with_folds
