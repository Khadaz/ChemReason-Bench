"""
ChemReason-Bench Training Framework

A clean, modular framework for SFT and GRPO training on chemical reasoning tasks.

Modules:
    - config: YAML configuration loading and CLI argument handling
    - data_sft: Dataset and DataLoader for supervised fine-tuning
    - data_rl: Dataset and DataBuffer for RL training
    - modeling: Model loading with LoRA support and log probability computation
    - rewards: Per-sample reward functions for all six task types
    - trainer_sft: SFT training loop
    - trainer_grpo: GRPO/RL training loop
    - main: CLI entry point

Usage:
    python -m chemreason.main --config config/train_chemreason.yaml --mode sft
    python -m chemreason.main --config config/train_chemreason.yaml --mode grpo
    python -m chemreason.main --config config/train_chemreason.yaml --mode sft_grpo
"""

from .config import (
    TrainConfig,
    ModelConfig,
    DataConfig,
    SFTConfig,
    RLConfig,
    LoggingConfig,
    load_config,
    save_config,
    create_parser,
    apply_cli_overrides,
)

from .data_sft import (
    SFTDataset,
    SFTDataCollator,
    create_sft_dataloader,
)

from .data_rl import (
    RLDataset,
    RLDataBuffer,
    create_rl_dataloader,
    TASK_TYPES,
)

from .modeling import (
    load_tokenizer,
    load_base_model,
    load_model_with_lora,
    load_checkpoint,
    save_model,
    LogProbComputer,
    compute_kl_divergence,
    generate_with_logprobs,
)

from .rewards import (
    compute_reward,
    reward_ordering,
    reward_contrastive_choice,
    reward_binary_classification,
    reward_step_completion,
    reward_rationalization,
    parse_model_output,
    normalize_text,
    tokenize_for_f1,
    compute_token_f1,
)

from .trainer_sft import (
    SFTTrainer,
    run_sft_training,
)

from .trainer_grpo import (
    GRPOTrainer,
    run_grpo_training,
)


__version__ = "0.1.0"
__author__ = "ChemReason Team"

__all__ = [
    # Config
    "TrainConfig",
    "ModelConfig", 
    "DataConfig",
    "SFTConfig",
    "RLConfig",
    "LoggingConfig",
    "load_config",
    "save_config",
    "create_parser",
    "apply_cli_overrides",
    # Data
    "SFTDataset",
    "SFTDataCollator",
    "create_sft_dataloader",
    "RLDataset",
    "RLDataBuffer",
    "create_rl_dataloader",
    "TASK_TYPES",
    # Modeling
    "load_tokenizer",
    "load_base_model",
    "load_model_with_lora",
    "load_checkpoint",
    "save_model",
    "LogProbComputer",
    "compute_kl_divergence",
    "generate_with_logprobs",
    # Rewards
    "compute_reward",
    "reward_ordering",
    "reward_contrastive_choice",
    "reward_binary_classification",
    "reward_step_completion",
    "reward_rationalization",
    "parse_model_output",
    "normalize_text",
    "tokenize_for_f1",
    "compute_token_f1",
    # Trainers
    "SFTTrainer",
    "run_sft_training",
    "GRPOTrainer",
    "run_grpo_training",
]
