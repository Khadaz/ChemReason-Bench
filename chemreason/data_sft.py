"""
ChemReason-Bench SFT Data Module

Dataset and DataLoader for supervised fine-tuning with JSONL data.
Handles tokenization and label masking for causal language modeling.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Optional

import torch
from torch.utils.data import Dataset, DataLoader

logger = logging.getLogger(__name__)


class SFTDataset(Dataset):
    """
    Dataset for SFT training with JSONL format.
    
    Expected JSONL format:
    {
        "task_id": "...",
        "task_type": "...",
        "input": "<prompt text>",
        "output": "<target completion>"
    }
    
    Tokenizes input+output and creates labels with input portion masked (-100).
    """
    
    def __init__(
        self,
        data_path: str | Path,
        tokenizer: Any,
        max_seq_length: int = 2048,
        input_field: str = "input",
        output_field: str = "output",
    ):
        """
        Initialize SFT dataset.
        
        Args:
            data_path: Path to JSONL file.
            tokenizer: HuggingFace tokenizer instance.
            max_seq_length: Maximum sequence length for truncation.
            input_field: Field name for input text.
            output_field: Field name for output text.
        """
        self.data_path = Path(data_path)
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.input_field = input_field
        self.output_field = output_field
        
        # Load all samples
        self.samples: list[dict[str, Any]] = []
        self._load_data()
        
        logger.info(f"Loaded {len(self.samples)} samples from {self.data_path}")
    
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
                    if self.input_field not in sample or self.output_field not in sample:
                        logger.warning(
                            f"Line {line_num}: Missing required fields "
                            f"'{self.input_field}' or '{self.output_field}'"
                        )
                        continue
                    self.samples.append(sample)
                except json.JSONDecodeError as e:
                    logger.warning(f"Line {line_num}: JSON parse error - {e}")
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        """
        Get a tokenized sample with proper label masking.
        
        Returns dict with:
            - input_ids: Token IDs for full sequence
            - attention_mask: Attention mask
            - labels: Token IDs with input portion masked as -100
        """
        sample = self.samples[idx]
        input_text = sample[self.input_field]
        output_text = sample[self.output_field]
        
        # Tokenize input separately to get its length
        input_encoding = self.tokenizer(
            input_text,
            add_special_tokens=True,
            truncation=False,
        )
        input_length = len(input_encoding["input_ids"])
        
        # Create full sequence: input + output + eos
        # We use the chat template if available, otherwise simple concatenation
        if hasattr(self.tokenizer, "apply_chat_template"):
            # For instruction-tuned models with chat templates
            messages = [
                {"role": "user", "content": input_text},
                {"role": "assistant", "content": output_text}
            ]
            full_text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False
            )
            full_encoding = self.tokenizer(
                full_text,
                add_special_tokens=False,
                truncation=True,
                max_length=self.max_seq_length,
                return_tensors="pt",
            )
            # Find where assistant response starts
            # This is a heuristic - may need adjustment per model
            user_part = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": input_text}],
                tokenize=False,
                add_generation_prompt=True
            )
            user_encoding = self.tokenizer(
                user_part,
                add_special_tokens=False,
                truncation=False,
            )
            input_length = len(user_encoding["input_ids"])
        else:
            # Simple concatenation with separator
            sep_token = self.tokenizer.sep_token or "\n"
            eos_token = self.tokenizer.eos_token or ""
            full_text = input_text + sep_token + output_text + eos_token
            
            full_encoding = self.tokenizer(
                full_text,
                add_special_tokens=True,
                truncation=True,
                max_length=self.max_seq_length,
                return_tensors="pt",
            )
            # Recalculate input length with special tokens
            input_with_sep = input_text + sep_token
            input_enc = self.tokenizer(
                input_with_sep,
                add_special_tokens=True,
                truncation=False,
            )
            input_length = len(input_enc["input_ids"])
        
        input_ids = full_encoding["input_ids"].squeeze(0)
        attention_mask = full_encoding["attention_mask"].squeeze(0)
        
        # Create labels: mask input portion with -100
        labels = input_ids.clone()
        labels[:input_length] = -100
        
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


class SFTDataCollator:
    """
    Data collator for SFT that handles padding.
    """
    
    def __init__(
        self,
        tokenizer: Any,
        pad_to_multiple_of: Optional[int] = 8,
    ):
        """
        Initialize collator.
        
        Args:
            tokenizer: HuggingFace tokenizer.
            pad_to_multiple_of: Pad sequences to multiple of this value.
        """
        self.tokenizer = tokenizer
        self.pad_to_multiple_of = pad_to_multiple_of
        
        # Ensure padding token is set
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
    
    def __call__(self, features: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        """
        Collate batch with dynamic padding.
        
        Args:
            features: List of feature dicts from dataset.
            
        Returns:
            Batched and padded tensors.
        """
        # Find max length in batch
        max_length = max(f["input_ids"].size(0) for f in features)
        
        # Optionally pad to multiple
        if self.pad_to_multiple_of:
            max_length = (
                (max_length + self.pad_to_multiple_of - 1)
                // self.pad_to_multiple_of
                * self.pad_to_multiple_of
            )
        
        batch_input_ids = []
        batch_attention_mask = []
        batch_labels = []
        
        for f in features:
            seq_len = f["input_ids"].size(0)
            padding_len = max_length - seq_len
            
            if padding_len > 0:
                # Pad on the right
                input_ids = torch.cat([
                    f["input_ids"],
                    torch.full((padding_len,), self.tokenizer.pad_token_id, dtype=torch.long)
                ])
                attention_mask = torch.cat([
                    f["attention_mask"],
                    torch.zeros(padding_len, dtype=torch.long)
                ])
                labels = torch.cat([
                    f["labels"],
                    torch.full((padding_len,), -100, dtype=torch.long)
                ])
            else:
                input_ids = f["input_ids"]
                attention_mask = f["attention_mask"]
                labels = f["labels"]
            
            batch_input_ids.append(input_ids)
            batch_attention_mask.append(attention_mask)
            batch_labels.append(labels)
        
        return {
            "input_ids": torch.stack(batch_input_ids),
            "attention_mask": torch.stack(batch_attention_mask),
            "labels": torch.stack(batch_labels),
        }


def create_sft_dataloader(
    data_path: str | Path,
    tokenizer: Any,
    batch_size: int,
    max_seq_length: int = 2048,
    shuffle: bool = True,
    num_workers: int = 4,
    pin_memory: bool = True,
) -> DataLoader:
    """
    Create a DataLoader for SFT training.
    
    Args:
        data_path: Path to JSONL data file.
        tokenizer: HuggingFace tokenizer.
        batch_size: Batch size.
        max_seq_length: Maximum sequence length.
        shuffle: Whether to shuffle data.
        num_workers: Number of data loading workers.
        pin_memory: Whether to pin memory.
        
    Returns:
        DataLoader instance.
    """
    dataset = SFTDataset(
        data_path=data_path,
        tokenizer=tokenizer,
        max_seq_length=max_seq_length,
    )
    
    collator = SFTDataCollator(tokenizer=tokenizer)
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collator,
        pin_memory=pin_memory,
        drop_last=False,
    )
    
    return dataloader


if __name__ == "__main__":
    # Test with dummy data
    from transformers import AutoTokenizer
    
    # Create dummy data
    dummy_data = [
        {"task_id": "test_1", "task_type": "ordering", "input": "Order these steps:", "output": "1, 2, 3"},
        {"task_id": "test_2", "task_type": "step_validation", "input": "Is this valid?", "output": "YES"},
    ]
    
    test_path = Path("/tmp/test_sft.jsonl")
    with open(test_path, "w") as f:
        for sample in dummy_data:
            f.write(json.dumps(sample) + "\n")
    
    # Test loading (requires actual tokenizer)
    print(f"Created test file at {test_path}")
    print("To test, run with a real tokenizer.")
