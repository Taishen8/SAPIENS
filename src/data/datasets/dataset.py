from torch.utils.data import Dataset, DataLoader
import torch
import numpy as np
from itertools import cycle
import random
import polars as pl

# Amino acid alphabet: 0=padding, 1=[CLS], 2=[SEP], 3+=amino acids
animos = list(
    "012AVLIMFWPHKRDESTCYNQGUOXZβ"
)
alphabet = {k: v for v, k in enumerate(animos)}


class BaseDataset(Dataset):
    """Base class for all datasets."""
    pass


class SADatasetV2(BaseDataset):
    def __init__(self, path_csv, pad_len=30):
        """Dataset for self-assembly (SA) task

        Args:
            path_csv (str): Path to CSV file
            pad_len (int): Maximum sequence length
        """
        df = pl.read_csv(path_csv, comment_prefix="#")
        self.data = []
        self.pad_len = pad_len

        for i, r in enumerate(df.rows(named=True)):
            # Skip if 'sa' column exists but value is invalid
            if "sa" in r and r["sa"] not in ["YES", "NO"]:
                continue

            seq = r["seq"]
            if len(seq) + 2 > pad_len:
                continue

            # Create sequence tokens
            try:
                seq_token = torch.tensor(
                    [1]
                    + [alphabet[x] for x in seq]
                    + [2]
                    + (pad_len - 2 - len(seq)) * [0]
                )
            except KeyError as e:
                print(f"KeyError: {e} for seq: {seq}")
                raise e
            # Use label if available, otherwise use dummy value for inference
            if "sa" in r:
                target = torch.tensor(1.0 if r["sa"] == "YES" else 0.0)
            else:
                target = torch.tensor(0.0)  # Dummy target for inference
            ref = str(r.get("ref", i))  # Use index as fallback reference
            seq_mask = torch.ones(len(seq_token))
            seq_mask[: (len(seq_token) - seq_token.eq(0).sum()).item()] = 0
            self.data.append((seq_token, seq_mask, target, ref))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


class KcatKmDatasetV2(BaseDataset):
    def __init__(self, path_csv, pad_len=30):
        """Dataset for kcat/Km task

        Args:
            path_csv (str): Path to CSV file
            pad_len (int): Maximum sequence length
        """
        df = pl.read_csv(path_csv, comment_prefix="#")
        self.data = []
        self.pad_len = pad_len

        for i, r in enumerate(df.rows(named=True)):
            # Skip if 'kcat/Km' column exists but value is invalid
            if "kcat/Km" in r and (r["kcat/Km"] is None or np.isnan(r["kcat/Km"])):
                continue

            seq = r["seq"]
            if len(seq) + 2 > pad_len:
                continue

            # Create sequence tokens
            seq_token = torch.tensor(
                [1] + [alphabet[x] for x in seq] + [2] + (pad_len - 2 - len(seq)) * [0]
            )

            # Store sequence, target and reference
            if "kcat/Km" in r:
                target = float(r["kcat/Km"])
            else:
                target = 0.0  # Dummy target for inference
            target = torch.tensor(target)
            ref = str(r.get("ref", i))  # Use index as fallback reference
            seq_mask = torch.ones(len(seq_token))
            seq_mask[: (len(seq_token) - seq_token.eq(0).sum()).item()] = 0
            self.data.append((seq_token, seq_mask, target, ref))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


class ReconstructionDataset(BaseDataset):
    def __init__(self, path_csv, pad_len=30):
        """Dataset for sequence reconstruction task

        Args:
            path_csv (str): Path to CSV file
            pad_len (int): Maximum sequence length
        """
        df = pl.read_csv(path_csv, comment_prefix="#")
        self.data = []
        self.pad_len = pad_len

        for i, r in enumerate(df.rows(named=True)):
            seq = r["seq"]
            if len(seq) + 2 > pad_len:
                continue

            # Create sequence tokens (both input and target)
            seq_token = torch.tensor(
                [1] + [alphabet[x] for x in seq] + [2] + (pad_len - 2 - len(seq)) * [0]
            )
            target = seq_token.clone()  # Use the same tokenized sequence as target
            ref = str(r.get("ref", i))  # Use index as fallback reference
            seq_mask = torch.ones(len(seq_token))
            seq_mask[: (len(seq_token) - seq_token.eq(0).sum()).item()] = 0
            self.data.append((seq_token, seq_mask, target, ref))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


class MultiTaskDatasetV2(BaseDataset):
    def __init__(
        self, task_datasets, task_configs, pad_len=30, dataset_size=100000, seed=42, n_folds=5
    ):
        """Initialize multi-task dataset with independent task datasets

        Args:
            task_datasets (dict): Dictionary mapping task names to their respective datasets
            task_configs (dict): Task configurations
            pad_len (int): Maximum sequence length
            dataset_size (int): Number of samples per epoch
            seed (int): Random seed for reproducible fold separation
            n_folds (int): Number of folds for cross-validation
        """
        self.task_datasets = task_datasets
        self.task_configs = task_configs
        self.pad_len = pad_len
        self.task_names = sorted(
            task_datasets.keys()
        )  # Sort to ensure consistent order
        self.dataset_size = dataset_size
        self.seed = seed
        self.n_folds = n_folds

        # Initialize modes
        self.current_fold = None
        self.is_test_mode = False

        # Set seed for reproducible shuffling
        random.seed(seed)
        np.random.seed(seed)

        # Step 1: Build sequence-to-tasks mapping
        # Maps: sequence_string -> {task_name: [indices]}
        sequence_to_tasks = {}
        
        for task_name, dataset in task_datasets.items():
            for i in range(len(dataset)):
                seq_token, seq_mask, target, _ = dataset[i]
                if self._is_valid_target(task_name, target):
                    # Convert token sequence back to amino acids
                    seq_str = "".join(
                        [
                            animos[idx.item()]
                            for idx in seq_token
                            if idx.item() not in [0, 1, 2]
                        ]
                    )  # Skip pad, cls, sep tokens
                    
                    if seq_str not in sequence_to_tasks:
                        sequence_to_tasks[seq_str] = {}
                    if task_name not in sequence_to_tasks[seq_str]:
                        sequence_to_tasks[seq_str][task_name] = []
                    sequence_to_tasks[seq_str][task_name].append(i)

        if not sequence_to_tasks:
            raise ValueError("No valid sequences found across all tasks")

        # Step 2: Separate sequences with and without kcat/Km
        sequences_with_kcat = []
        sequences_without_kcat = []
        
        for seq_str, task_indices in sequence_to_tasks.items():
            if "kcat/Km" in task_indices:
                sequences_with_kcat.append(seq_str)
            else:
                sequences_without_kcat.append(seq_str)

        # Step 3: Shuffle both groups
        random.shuffle(sequences_with_kcat)
        random.shuffle(sequences_without_kcat)

        # Step 4: Initialize fold structures
        sequence_folds = [[] for _ in range(n_folds)]

        # Step 5: First, evenly distribute sequences WITH kcat/Km
        fold_size_kcat = len(sequences_with_kcat) // n_folds
        for i in range(n_folds - 1):
            start_idx = i * fold_size_kcat
            end_idx = (i + 1) * fold_size_kcat
            sequence_folds[i].extend(sequences_with_kcat[start_idx:end_idx])
        # Last fold gets remaining sequences
        sequence_folds[n_folds - 1].extend(sequences_with_kcat[(n_folds - 1) * fold_size_kcat:])

        # Step 6: Then, evenly distribute sequences WITHOUT kcat/Km
        fold_size_no_kcat = len(sequences_without_kcat) // n_folds
        for i in range(n_folds - 1):
            start_idx = i * fold_size_no_kcat
            end_idx = (i + 1) * fold_size_no_kcat
            sequence_folds[i].extend(sequences_without_kcat[start_idx:end_idx])
        # Last fold gets remaining sequences
        sequence_folds[n_folds - 1].extend(sequences_without_kcat[(n_folds - 1) * fold_size_no_kcat:])

        # Step 7: Map sequence folds back to task-specific index folds
        self.task_folds = {}
        for task_name in self.task_names:
            self.task_folds[task_name] = [[] for _ in range(n_folds)]

        for fold_idx, seq_list in enumerate(sequence_folds):
            for seq_str in seq_list:
                # Add indices for all tasks this sequence appears in
                for task_name in self.task_names:
                    if task_name in sequence_to_tasks[seq_str]:
                        for idx in sequence_to_tasks[seq_str][task_name]:
                            self.task_folds[task_name][fold_idx].append(idx)

        # Print fold statistics
        print(f"\nSequence-level fold assignment (seed={seed}):")
        print(f"Total unique sequences: {len(sequence_to_tasks)}")
        print(f"  Sequences with kcat/Km: {len(sequences_with_kcat)}")
        print(f"  Sequences without kcat/Km: {len(sequences_without_kcat)}")
        
        for task_name in self.task_names:
            fold_sizes = [len(fold) for fold in self.task_folds[task_name]]
            total_samples = sum(fold_sizes)
            print(f"\nTask {task_name}:")
            print(f"  Total samples: {total_samples}")
            print(f"  Samples per fold: {fold_sizes}")
            print(f"  Fold size range: {min(fold_sizes)} - {max(fold_sizes)} "
                  f"(std: {np.std(fold_sizes):.1f})")

    def set_fold(self, fold_idx, is_test=False):
        """Set the current fold and mode (train/test)

        Args:
            fold_idx (int): Index of the current fold
            is_test (bool): Whether to use this fold as test set
        """
        self.current_fold = fold_idx
        self.is_test_mode = is_test

        if is_test:
            # For test mode, we only use the current fold
            self.current_indices = {}
            for task_name in self.task_names:
                self.current_indices[task_name] = self.task_folds[task_name][fold_idx]
        else:
            # For train mode, we use all other folds
            self.current_indices = {}
            for task_name in self.task_names:
                train_indices = []
                for i in range(len(self.task_folds[task_name])):
                    if i != fold_idx:
                        train_indices.extend(self.task_folds[task_name][i])
                self.current_indices[task_name] = train_indices

        # Generate initial epoch indices
        self._generate_epoch_indices()

    def _generate_epoch_indices(self):
        """Generate random indices for each task for the epoch"""
        self.task_sample_indices = {}
        for task_name in self.task_names:
            valid_indices = self.current_indices[task_name]
            if not valid_indices:
                raise ValueError(
                    f"No valid samples found for task {task_name} in the current split"
                )

            # For test mode, use all indices in order
            if self.is_test_mode:
                self.task_sample_indices[task_name] = valid_indices
            else:
                # For train mode, sample with replacement
                sampled_idx = np.random.choice(
                    valid_indices, size=self.dataset_size, replace=True
                )
                self.task_sample_indices[task_name] = sampled_idx

    def on_epoch_end(self):
        """Call this at the end of each epoch to regenerate indices"""
        if not self.is_test_mode:
            self._generate_epoch_indices()

    def __len__(self):
        if self.is_test_mode:
            # Use the maximum number of test samples across tasks
            return max(len(indices) for indices in self.current_indices.values())
        return self.dataset_size

    def __getitem__(self, idx):
        """Get a sample from the dataset

        Args:
            idx (int): Index in [0, dataset_size)

        Returns:
            dict: A dictionary containing valid data for all tasks
        """
        if self.current_fold is None:
            raise RuntimeError("Must call set_fold before using the dataset")

        batch_data = {}

        for task_name in self.task_names:
            # Get the actual index for this task
            if self.is_test_mode:
                # For test mode, use modulo to handle cases where tasks have different numbers of samples
                actual_idx = self.task_sample_indices[task_name][
                    idx % len(self.task_sample_indices[task_name])
                ]
            else:
                actual_idx = self.task_sample_indices[task_name][idx]

            # Get the data
            seq_token, seq_mask, target, ref = self.task_datasets[task_name][actual_idx]

            # Create sequence mask
            seq_mask = torch.ones(len(seq_token))
            seq_mask[: (len(seq_token) - seq_token.eq(0).sum()).item()] = 0

            batch_data[task_name] = {
                "seq_token": seq_token,
                "seq_mask": seq_mask,
                "target": target,
                "ref": ref,
            }

        return batch_data

    def _is_valid_target(self, task_name, target):
        """Determine if a target is valid based on task-specific logic

        Args:
            task_name (str): Name of the task
            target: Target value (must be a tensor)

        Returns:
            bool: True if target is valid for this task
        """
        if not isinstance(target, torch.Tensor):
            return False

        if task_name == "reconstruction":
            # For reconstruction, target should be a 1D tensor of token indices
            return len(target.shape) == 1
        else:
            # For sa and kcat/Km, target should be a scalar tensor != -1
            return target.numel() == 1 and target.item() != -1


class SingleTaskDatasetV2(BaseDataset):
    def __init__(
        self, base_dataset, pad_len=30, dataset_size=100000, seed=42, n_folds=5
    ):
        """Initialize single-task dataset wrapper with dataset_size support

        Args:
            base_dataset: The underlying single-task dataset (SADatasetV2, KcatKmDatasetV2, etc.)
            pad_len (int): Maximum sequence length
            dataset_size (int): Number of samples per epoch (if None, uses full dataset)
            seed (int): Random seed for reproducible fold separation
            n_folds (int): Number of folds for cross-validation
        """
        self.base_dataset = base_dataset
        self.pad_len = pad_len
        self.dataset_size = dataset_size
        self.seed = seed
        self.n_folds = n_folds

        # Initialize modes
        self.current_fold = None
        self.is_test_mode = False

        # Set seed for reproducible shuffling
        random.seed(seed)
        np.random.seed(seed)

        # Collect valid indices
        valid_indices = []
        for i in range(len(base_dataset)):
            seq_token, seq_mask, target, _ = base_dataset[i]
            # Check if target is valid (not -1)
            if isinstance(target, torch.Tensor) and target.numel() == 1:
                if target.item() != -1:
                    valid_indices.append(i)
            elif isinstance(target, torch.Tensor) and len(target.shape) == 1:
                # For reconstruction task, all targets are valid
                valid_indices.append(i)

        if not valid_indices:
            raise ValueError("No valid samples found in the dataset")

        # Shuffle indices with seed
        random.shuffle(valid_indices)

        # Split into roughly equal folds
        fold_size = len(valid_indices) // n_folds
        self.folds = []
        for i in range(n_folds - 1):
            start_idx = i * fold_size
            end_idx = (i + 1) * fold_size
            self.folds.append(valid_indices[start_idx:end_idx])

        # Last fold gets remaining indices
        self.folds.append(valid_indices[(n_folds - 1) * fold_size :])

        # Print basic fold statistics
        print(f"\nSingle Task Dataset (seed={seed}):")
        print(f"Total valid samples: {len(valid_indices)}")
        print(f"Samples per fold: {[len(fold) for fold in self.folds]}")

    def set_fold(self, fold_idx, is_test=False):
        """Set the current fold and mode (train/test)

        Args:
            fold_idx (int): Index of the current fold
            is_test (bool): Whether to use this fold as test set
        """
        self.current_fold = fold_idx
        self.is_test_mode = is_test

        if is_test:
            # For test mode, we only use the current fold
            self.current_indices = self.folds[fold_idx]
        else:
            # For train mode, we use all other folds
            train_indices = []
            for i in range(len(self.folds)):
                if i != fold_idx:
                    train_indices.extend(self.folds[i])
            self.current_indices = train_indices

        # Generate initial epoch indices
        self._generate_epoch_indices()

    def _generate_epoch_indices(self):
        """Generate random indices for the epoch"""
        if not self.current_indices:
            raise ValueError("No valid samples found in the current split")

        # For test mode, use all indices in order
        if self.is_test_mode:
            self.sample_indices = self.current_indices
        else:
            # For train mode, sample with replacement if dataset_size is set
            if self.dataset_size is not None:
                self.sample_indices = np.random.choice(
                    self.current_indices, size=self.dataset_size, replace=True
                )
            else:
                # If dataset_size is None, use all indices
                self.sample_indices = self.current_indices

    def on_epoch_end(self):
        """Call this at the end of each epoch to regenerate indices"""
        if not self.is_test_mode and self.dataset_size is not None:
            self._generate_epoch_indices()

    def __len__(self):
        if self.is_test_mode:
            return len(self.current_indices)
        if self.dataset_size is not None:
            return self.dataset_size
        return len(self.current_indices)

    def __getitem__(self, idx):
        """Get a sample from the dataset

        Args:
            idx (int): Index in [0, dataset_size) for training or [0, len(test_indices)) for testing

        Returns:
            tuple: (seq_token, seq_mask, target, ref)
        """
        if self.current_fold is None:
            raise RuntimeError("Must call set_fold before using the dataset")

        # Get the actual index
        if self.is_test_mode:
            actual_idx = self.sample_indices[idx % len(self.sample_indices)]
        else:
            if self.dataset_size is not None:
                actual_idx = self.sample_indices[idx]
            else:
                actual_idx = self.sample_indices[idx % len(self.sample_indices)]

        # Get the data from base dataset
        return self.base_dataset[actual_idx]


class InferenceDataset(BaseDataset):
    def __init__(self, path_csv, pad_len=30):
        """Initialize inference dataset that only requires 'seq' field

        Args:
            path_csv (str): Path to CSV file
            pad_len (int): Maximum sequence length
        """
        self.pad_len = pad_len

        # Read data
        df = pl.read_csv(path_csv, comment_prefix="#")
        if "seq" not in df.columns:
            raise ValueError("Input CSV must contain a 'seq' column")

        self.data = []

        for i, r in enumerate(df.rows(named=True)):
            seq = r["seq"]
            if len(seq) > pad_len:
                print(
                    f"Warning: Sequence at index {i} exceeds maximum length and will be skipped: {seq}"
                )
                continue

            # Create sequence tokens
            seq_token = torch.tensor(
                [1] + [alphabet[x] for x in seq] + [2] + (pad_len - len(seq)) * [0]
            )

            # Create sequence mask
            seq_mask = torch.ones(len(seq_token))
            seq_mask[: len(seq) + 2] = 0

            # Store data with reference index for tracking
            self.data.append((seq_token, seq_mask, i))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


if __name__ == "__main__":
    # Simple test
    print("Dataset module loaded successfully")
    print(f"Alphabet size: {len(alphabet)}")
    print(f"Amino acids: {animos}")

