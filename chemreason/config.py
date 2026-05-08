"""
ChemReason-Bench Training Configuration Module

Handles YAML config loading and CLI argument parsing with overrides.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml


@dataclass
class ModelConfig:
    """Model configuration."""
    base_model_name: str = "meta-llama/Meta-Llama-3.1-8B-Instruct"
    tokenizer_name: Optional[str] = None  # Defaults to base_model_name if None
    use_lora: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: list[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )
    torch_dtype: str = "bfloat16"  # "float32", "float16", "bfloat16"
    trust_remote_code: bool = True
    attn_implementation: Optional[str] = "flash_attention_2"  # or "sdpa", None

    def __post_init__(self):
        if self.tokenizer_name is None:
            self.tokenizer_name = self.base_model_name


@dataclass
class DataConfig:
    """Data paths configuration."""
    sft_train_path: str = "train_data/sft_train.jsonl"
    sft_dev_path: str = "train_data/sft_dev.jsonl"
    rl_train_path: str = "train_data/rl_train.jsonl"
    rl_dev_path: str = "train_data/rl_dev.jsonl"


@dataclass
class SFTConfig:
    """SFT training configuration."""
    epochs: int = 3
    learning_rate: float = 2e-5
    batch_size: int = 4
    gradient_accumulation_steps: int = 4
    max_seq_length: int = 2048
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    eval_steps: int = 500
    save_steps: int = 500
    logging_steps: int = 50
    fp16: bool = False
    bf16: bool = True
    dataloader_num_workers: int = 4


@dataclass
class RLConfig:
    """GRPO/RL training configuration."""
    steps: int = 1000
    learning_rate: float = 1e-6
    batch_size: int = 2
    gradient_accumulation_steps: int = 8
    num_generations_per_sample: int = 4
    max_prompt_length: int = 1536
    max_generation_length: int = 512
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 50
    kl_beta: float = 0.1
    max_grad_norm: float = 1.0
    eval_steps: int = 100
    save_steps: int = 200
    logging_steps: int = 10
    warmup_steps: int = 50
    fp16: bool = False
    bf16: bool = True
    clip_range: float = 0.2  # PPO-style clipping (optional)
    use_ppo_clip: bool = False


@dataclass
class LoggingConfig:
    """Logging and output configuration."""
    output_dir: str = "outputs/chemreason"
    log_dir: str = "logs"
    save_total_limit: int = 3
    resume_from_checkpoint: Optional[str] = None


@dataclass
class TrainConfig:
    """Complete training configuration."""
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    sft: SFTConfig = field(default_factory=SFTConfig)
    rl: RLConfig = field(default_factory=RLConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    seed: int = 42
    device: str = "cuda"


def _update_dataclass_from_dict(dc: Any, d: dict[str, Any]) -> None:
    """Recursively update a dataclass instance from a dictionary."""
    for key, value in d.items():
        if hasattr(dc, key):
            attr = getattr(dc, key)
            if hasattr(attr, "__dataclass_fields__") and isinstance(value, dict):
                _update_dataclass_from_dict(attr, value)
            else:
                setattr(dc, key, value)


def load_config(config_path: str | Path) -> TrainConfig:
    """
    Load configuration from a YAML file.
    
    Args:
        config_path: Path to the YAML configuration file.
        
    Returns:
        TrainConfig object populated from the YAML file.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, "r") as f:
        yaml_dict = yaml.safe_load(f) or {}
    
    config = TrainConfig()
    _update_dataclass_from_dict(config, yaml_dict)
    
    return config


def apply_cli_overrides(config: TrainConfig, args: argparse.Namespace) -> TrainConfig:
    """
    Apply CLI argument overrides to the configuration.
    
    Args:
        config: Base configuration.
        args: Parsed CLI arguments.
        
    Returns:
        Updated configuration.
    """
    # Apply direct overrides
    if hasattr(args, "seed") and args.seed is not None:
        config.seed = args.seed
    if hasattr(args, "device") and args.device is not None:
        config.device = args.device
    if hasattr(args, "output_dir") and args.output_dir is not None:
        config.logging.output_dir = args.output_dir
    if hasattr(args, "resume") and args.resume is not None:
        config.logging.resume_from_checkpoint = args.resume
    
    # Apply any dot-notation overrides (e.g., --set model.use_lora=false)
    if hasattr(args, "set_values") and args.set_values:
        for kv in args.set_values:
            if "=" not in kv:
                continue
            key, val = kv.split("=", 1)
            parts = key.split(".")
            obj = config
            for part in parts[:-1]:
                obj = getattr(obj, part)
            # Try to cast to appropriate type
            final_attr = parts[-1]
            current_val = getattr(obj, final_attr)
            if isinstance(current_val, bool):
                val = val.lower() in ("true", "1", "yes")
            elif isinstance(current_val, int):
                val = int(val)
            elif isinstance(current_val, float):
                val = float(val)
            elif isinstance(current_val, list):
                val = yaml.safe_load(val)
            setattr(obj, final_attr, val)
    
    return config


def create_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="ChemReason-Bench Training Framework",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument(
        "--config", "-c",
        type=str,
        required=True,
        help="Path to YAML configuration file"
    )
    parser.add_argument(
        "--mode", "-m",
        type=str,
        choices=["sft", "grpo", "sft_grpo"],
        required=True,
        help="Training mode: 'sft', 'grpo', or 'sft_grpo'"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed (overrides config)"
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to use (overrides config)"
    )
    parser.add_argument(
        "--output-dir", "-o",
        type=str,
        default=None,
        help="Output directory (overrides config)"
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume from"
    )
    parser.add_argument(
        "--set", "-s",
        dest="set_values",
        action="append",
        default=[],
        help="Override config values with dot notation, e.g., -s model.use_lora=false"
    )
    
    return parser


def save_config(config: TrainConfig, save_path: str | Path) -> None:
    """
    Save configuration to a YAML file.
    
    Args:
        config: Configuration to save.
        save_path: Path to save the YAML file.
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    def dataclass_to_dict(dc: Any) -> dict:
        if hasattr(dc, "__dataclass_fields__"):
            return {k: dataclass_to_dict(getattr(dc, k)) for k in dc.__dataclass_fields__}
        elif isinstance(dc, list):
            return [dataclass_to_dict(item) for item in dc]
        else:
            return dc
    
    config_dict = dataclass_to_dict(config)
    
    with open(save_path, "w") as f:
        yaml.dump(config_dict, f, default_flow_style=False, sort_keys=False)


# Example default config for reference
DEFAULT_CONFIG_YAML = """
# ChemReason-Bench Training Configuration

model:
  base_model_name: "meta-llama/Meta-Llama-3.1-8B-Instruct"
  tokenizer_name: null  # Uses base_model_name if null
  use_lora: true
  lora_r: 16
  lora_alpha: 32
  lora_dropout: 0.05
  lora_target_modules:
    - q_proj
    - k_proj
    - v_proj
    - o_proj
    - gate_proj
    - up_proj
    - down_proj
  torch_dtype: "bfloat16"
  trust_remote_code: true
  attn_implementation: "flash_attention_2"

data:
  sft_train_path: "data/sft_train.jsonl"
  sft_dev_path: "data/sft_dev.jsonl"
  rl_train_path: "data/rl_train.jsonl"
  rl_dev_path: "data/rl_dev.jsonl"

sft:
  epochs: 3
  learning_rate: 2.0e-5
  batch_size: 4
  gradient_accumulation_steps: 4
  max_seq_length: 2048
  warmup_ratio: 0.1
  weight_decay: 0.01
  max_grad_norm: 1.0
  eval_steps: 500
  save_steps: 500
  logging_steps: 50
  fp16: false
  bf16: true
  dataloader_num_workers: 4

rl:
  steps: 1000
  learning_rate: 1.0e-6
  batch_size: 2
  gradient_accumulation_steps: 8
  num_generations_per_sample: 4
  max_prompt_length: 1536
  max_generation_length: 512
  temperature: 0.7
  top_p: 0.9
  top_k: 50
  kl_beta: 0.1
  max_grad_norm: 1.0
  eval_steps: 100
  save_steps: 200
  logging_steps: 10
  warmup_steps: 50
  fp16: false
  bf16: true
  clip_range: 0.2
  use_ppo_clip: false

logging:
  output_dir: "outputs/chemreason"
  log_dir: "logs"
  save_total_limit: 3
  resume_from_checkpoint: null

seed: 42
device: "cuda"
"""


if __name__ == "__main__":
    # Generate a default config file
    default_config_path = Path("config/train_chemreason.yaml")
    default_config_path.parent.mkdir(parents=True, exist_ok=True)
    with open(default_config_path, "w") as f:
        f.write(DEFAULT_CONFIG_YAML)
    print(f"Generated default config at: {default_config_path}")
