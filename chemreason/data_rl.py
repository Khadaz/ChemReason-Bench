"""
ChemReason-Bench RL Data Module

Dataset for GRPO/RL training with JSONL data containing ground truth.
Returns raw sample dicts for use in RL training loops.
"""

from __future__ import annotations

import json
import logging
import random
from pathlib import Path
from typing import Any, Iterator, Optional

import torch
from torch.utils.data import Dataset, DataLoader, Sampler

logger = logging.getLogger(__name__)


# Task type constants
TASK_TYPES = {
    "ordering",
    "contrastive_choice",
    "step_validation",
    "condition_validation",
    "step_completion",
    "rationalization",
}


class RLDataset(Dataset):
    """
    Dataset for RL training with JSONL format.
    
    Expected JSONL format:
    {
        "task_id": "...",
        "task_type": "ordering|contrastive_choice|step_validation|condition_validation|step_completion|rationalization",
        "input": "<prompt text for generation>",
        "ground_truth": { ... task-specific ground truth ... },
        "meta": { ... optional metadata ... }
    }
    
    Returns raw sample dicts for RL loops to process.
    """
    
    def __init__(
        self,
        data_path: str | Path,
        filter_task_types: Optional[set[str]] = None,
    ):
        """
        Initialize RL dataset.
        
        Args:
            data_path: Path to JSONL file.
            filter_task_types: Optional set of task types to include.
                              If None, all task types are included.
        """
        self.data_path = Path(data_path)
        self.filter_task_types = filter_task_types
        
        self.samples: list[dict[str, Any]] = []
        self.task_type_indices: dict[str, list[int]] = {t: [] for t in TASK_TYPES}
        
        self._load_data()
        
        logger.info(f"Loaded {len(self.samples)} RL samples from {self.data_path}")
        for task_type, indices in self.task_type_indices.items():
            if indices:
                logger.info(f"  - {task_type}: {len(indices)} samples")
    
    def _load_data(self) -> None:
        """Load JSONL data file."""
        if not self.data_path.exists():
            raise FileNotFoundError(f"Data file not found: {self.data_path}")
        
        with open(self.data_path, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    sample = json.loads(line)
                    
                    # Validate required fields
                    if "task_type" not in sample:
                        logger.warning(f"Line {line_num}: Missing 'task_type'")
                        continue
                    if "input" not in sample:
                        logger.warning(f"Line {line_num}: Missing 'input'")
                        continue
                    if "ground_truth" not in sample:
                        logger.warning(f"Line {line_num}: Missing 'ground_truth'")
                        continue
                    
                    task_type = sample["task_type"]
                    if task_type not in TASK_TYPES:
                        logger.warning(f"Line {line_num}: Unknown task_type '{task_type}'")
                        continue
                    
                    # Apply filter if specified
                    if self.filter_task_types and task_type not in self.filter_task_types:
                        continue
                    
                    idx = len(self.samples)
                    self.samples.append(sample)
                    self.task_type_indices[task_type].append(idx)
                    
                except json.JSONDecodeError as e:
                    logger.warning(f"Line {line_num}: JSON parse error - {e}")
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> dict[str, Any]:
        """
        Get a raw sample dict.
        
        Returns the sample dict with:
            - task_id: Unique identifier
            - task_type: One of the six task types
            - input: Prompt text for generation
            - ground_truth: Task-specific ground truth
            - meta: Optional metadata
        """
        return self.samples[idx]
    
    def get_samples_by_task(self, task_type: str) -> list[dict[str, Any]]:
        """Get all samples for a specific task type."""
        if task_type not in TASK_TYPES:
            raise ValueError(f"Unknown task type: {task_type}")
        return [self.samples[i] for i in self.task_type_indices[task_type]]
    
    def get_task_distribution(self) -> dict[str, int]:
        """Get count of samples per task type."""
        return {t: len(indices) for t, indices in self.task_type_indices.items() if indices}


class BalancedTaskSampler(Sampler):
    """
    Sampler that balances sampling across task types.
    
    Ensures each batch has roughly equal representation of different tasks.
    """
    
    def __init__(
        self,
        dataset: RLDataset,
        batch_size: int,
        shuffle: bool = True,
        seed: int = 42,
    ):
        """
        Initialize balanced sampler.
        
        Args:
            dataset: RLDataset instance.
            batch_size: Batch size.
            shuffle: Whether to shuffle within task types.
            seed: Random seed for reproducibility.
        """
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.rng = random.Random(seed)
        
        # Get active task types (those with samples)
        self.active_tasks = [
            t for t, indices in dataset.task_type_indices.items() if indices
        ]
        self.task_indices = {
            t: list(dataset.task_type_indices[t]) for t in self.active_tasks
        }
    
    def __iter__(self) -> Iterator[int]:
        # Shuffle indices within each task if needed
        if self.shuffle:
            for t in self.active_tasks:
                self.rng.shuffle(self.task_indices[t])
        
        # Round-robin sampling across tasks
        task_pointers = {t: 0 for t in self.active_tasks}
        total_samples = len(self.dataset)
        yielded = 0
        
        while yielded < total_samples:
            for task in self.active_tasks:
                indices = self.task_indices[task]
                ptr = task_pointers[task]
                
                if ptr < len(indices):
                    yield indices[ptr]
                    task_pointers[task] += 1
                    yielded += 1
                    
                    if yielded >= total_samples:
                        break
    
    def __len__(self) -> int:
        return len(self.dataset)


def rl_collate_fn(samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Simple collate function that just returns the list of sample dicts.
    
    RL training handles tokenization and batching differently
    (generation followed by reward computation).
    """
    return samples


def create_rl_dataloader(
    data_path: str | Path,
    batch_size: int,
    shuffle: bool = True,
    balanced: bool = True,
    filter_task_types: Optional[set[str]] = None,
    seed: int = 42,
) -> DataLoader:
    """
    Create a DataLoader for RL training.
    
    Args:
        data_path: Path to JSONL data file.
        batch_size: Batch size.
        shuffle: Whether to shuffle data.
        balanced: Whether to use balanced task sampling.
        filter_task_types: Optional set of task types to include.
        seed: Random seed.
        
    Returns:
        DataLoader instance that yields lists of sample dicts.
    """
    dataset = RLDataset(
        data_path=data_path,
        filter_task_types=filter_task_types,
    )
    
    sampler = None
    if balanced and len(dataset.active_tasks if hasattr(dataset, 'active_tasks') else 
                       [t for t, i in dataset.task_type_indices.items() if i]) > 1:
        sampler = BalancedTaskSampler(
            dataset=dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            seed=seed,
        )
        shuffle = False  # Sampler handles shuffling
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        collate_fn=rl_collate_fn,
        num_workers=0,  # RL typically needs main process for generation
        drop_last=False,
    )
    
    return dataloader


class RLDataBuffer:
    """
    Buffer for RL data that supports efficient epoch iteration.
    
    Useful for RL training where we want to iterate through
    all data multiple times per training run.
    """
    
    def __init__(
        self,
        data_path: str | Path,
        batch_size: int,
        filter_task_types: Optional[set[str]] = None,
        seed: int = 42,
    ):
        """
        Initialize RL data buffer.
        
        Args:
            data_path: Path to JSONL data file.
            batch_size: Batch size.
            filter_task_types: Optional task type filter.
            seed: Random seed.
        """
        self.dataset = RLDataset(
            data_path=data_path,
            filter_task_types=filter_task_types,
        )
        self.batch_size = batch_size
        self.seed = seed
        self.rng = random.Random(seed)
        
        self._indices = list(range(len(self.dataset)))
        self._current_idx = 0
    
    def shuffle(self) -> None:
        """Shuffle the data indices."""
        self.rng.shuffle(self._indices)
        self._current_idx = 0
    
    def get_batch(self) -> list[dict[str, Any]]:
        """
        Get next batch of samples.
        
        Returns:
            List of sample dicts.
        """
        if self._current_idx >= len(self._indices):
            self.shuffle()
        
        end_idx = min(self._current_idx + self.batch_size, len(self._indices))
        batch_indices = self._indices[self._current_idx:end_idx]
        self._current_idx = end_idx
        
        return [self.dataset[i] for i in batch_indices]
    
    def __len__(self) -> int:
        return len(self.dataset)
    
    @property
    def num_batches(self) -> int:
        """Number of batches per epoch."""
        return (len(self.dataset) + self.batch_size - 1) // self.batch_size


if __name__ == "__main__":
    # Test with dummy data
    dummy_samples = [
        {
            "task_id": "ordering_001",
            "task_type": "ordering",
            "input": "Order these steps: A, B, C",
            "ground_truth": {"correct_order": ["A", "B", "C"]},
            "meta": {}
        },
        {
            "task_id": "choice_001",
            "task_type": "contrastive_choice",
            "input": "Which option is correct?",
            "ground_truth": {"correct_option_idx": 0, "correct_choice": "Option A"},
            "meta": {}
        },
        {
            "task_id": "step_val_001",
            "task_type": "step_validation",
            "input": "Is this step valid?",
            "ground_truth": {"label": True},
            "meta": {}
        },
    ]
    
    test_path = Path("/tmp/test_rl.jsonl")
    with open(test_path, "w") as f:
        for sample in dummy_samples:
            f.write(json.dumps(sample) + "\n")
    
    # Test loading
    dataset = RLDataset(test_path)
    print(f"Loaded {len(dataset)} samples")
    print(f"Task distribution: {dataset.get_task_distribution()}")
    
    # Test dataloader
    dataloader = create_rl_dataloader(test_path, batch_size=2)
    for batch in dataloader:
        print(f"Batch: {[s['task_id'] for s in batch]}")
