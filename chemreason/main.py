"""
ChemReason-Bench Training Main Entry Point

CLI for running SFT and GRPO training.

Usage:
    python -m chemreason.main --config config/train_chemreason.yaml --mode sft
    python -m chemreason.main --config config/train_chemreason.yaml --mode grpo --resume outputs/sft/best-step1000
    python -m chemreason.main --config config/train_chemreason.yaml --mode sft_grpo
"""

from __future__ import annotations

import logging
import random
import sys
from pathlib import Path

import numpy as np
import torch

from .config import (
    TrainConfig,
    create_parser,
    load_config,
    apply_cli_overrides,
    save_config,
)
from .trainer_sft import SFTTrainer
from .trainer_grpo import GRPOTrainer


def setup_logging(output_dir: str, log_level: str = "INFO") -> None:
    """
    Set up logging configuration.
    
    Args:
        output_dir: Directory for log files.
        log_level: Logging level (e.g. 'INFO', 'DEBUG').
    """
    log_dir = Path(output_dir) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    
    # Create formatters
    file_formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    console_formatter = logging.Formatter(
        "%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%H:%M:%S"
    )
    
    # Root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, log_level.upper(), logging.INFO))
    
    # Clear existing handlers
    root_logger.handlers = []
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(console_formatter)
    root_logger.addHandler(console_handler)
    
    # File handler
    file_handler = logging.FileHandler(log_dir / "training.log")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(file_formatter)
    root_logger.addHandler(file_handler)
    
    # Reduce noise from other libraries
    logging.getLogger("transformers").setLevel(logging.WARNING)
    logging.getLogger("torch").setLevel(logging.WARNING)


def set_seed(seed: int) -> None:
    """
    Set random seeds for reproducibility.
    
    Args:
        seed: Random seed.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    
    # For CUDA determinism (may impact performance)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def check_data_files(config: TrainConfig, mode: str) -> None:
    """
    Verify that required data files exist.
    
    Args:
        config: Training configuration.
        mode: Training mode.
    """
    required_files: list[str] = []
    
    if mode in ("sft", "sft_grpo"):
        required_files.extend([
            config.data.sft_train_path,
            config.data.sft_dev_path,
        ])
    
    if mode in ("grpo", "sft_grpo"):
        required_files.extend([
            config.data.rl_train_path,
            config.data.rl_dev_path,
        ])
    
    missing: list[str] = []
    for filepath in required_files:
        if not filepath:
            continue
        if not Path(filepath).exists():
            missing.append(filepath)
    
    if missing:
        raise FileNotFoundError(
            "Required data files not found:\n" +
            "\n".join(f"  - {f}" for f in missing)
        )


def run_sft(config: TrainConfig) -> str:
    """
    Run SFT training.
    
    Args:
        config: Training configuration.
        
    Returns:
        Path to best checkpoint.
    """
    logger = logging.getLogger(__name__)
    logger.info("=" * 60)
    logger.info("Starting SFT Training")
    logger.info("=" * 60)
    
    trainer = SFTTrainer(config)
    checkpoint_path = trainer.train()
    
    logger.info(f"SFT training complete. Best checkpoint: {checkpoint_path}")
    return checkpoint_path


def run_grpo(
    config: TrainConfig,
    sft_checkpoint: str | None = None,
) -> str:
    """
    Run GRPO training.
    
    Args:
        config: Training configuration.
        sft_checkpoint: Path to SFT checkpoint to initialize from.
        
    Returns:
        Path to best checkpoint.
    """
    logger = logging.getLogger(__name__)
    logger.info("=" * 60)
    logger.info("Starting GRPO Training")
    if sft_checkpoint:
        logger.info(f"Initializing from SFT checkpoint: {sft_checkpoint}")
    logger.info("=" * 60)
    
    trainer = GRPOTrainer(
        config=config,
        sft_checkpoint=sft_checkpoint,
    )
    checkpoint_path = trainer.train()
    
    logger.info(f"GRPO training complete. Best checkpoint: {checkpoint_path}")
    return checkpoint_path


def run_sft_grpo(config: TrainConfig) -> str:
    """
    Run SFT followed by GRPO training.
    
    Args:
        config: Training configuration.
        
    Returns:
        Path to final GRPO checkpoint.
    """
    logger = logging.getLogger(__name__)
    logger.info("=" * 60)
    logger.info("Starting SFT + GRPO Pipeline")
    logger.info("=" * 60)
    
    # Phase 1: SFT
    sft_checkpoint = run_sft(config)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    # Phase 2: GRPO
    grpo_checkpoint = run_grpo(config, sft_checkpoint=sft_checkpoint)
    
    logger.info("=" * 60)
    logger.info("SFT + GRPO Pipeline Complete")
    logger.info(f"SFT checkpoint: {sft_checkpoint}")
    logger.info(f"GRPO checkpoint: {grpo_checkpoint}")
    logger.info("=" * 60)
    
    return grpo_checkpoint


def main() -> None:
    """Main entry point."""
    # Parse arguments
    parser = create_parser()
    args = parser.parse_args()
    
    # Load and apply config
    config = load_config(args.config)
    config = apply_cli_overrides(config, args)
    
    # Set up logging
    log_level = getattr(getattr(config, "logging", None), "log_level", "INFO")
    setup_logging(config.logging.output_dir, log_level=log_level)
    logger = logging.getLogger(__name__)
    
    # Log configuration
    logger.info("=" * 60)
    logger.info("ChemReason-Bench Training")
    logger.info("=" * 60)
    logger.info(f"CLI args: {' '.join(sys.argv)}")
    logger.info(f"Mode: {args.mode}")
    logger.info(f"Config: {args.config}")
    logger.info(f"Output dir: {config.logging.output_dir}")
    logger.info(f"Device (requested): {config.device}")
    logger.info(f"Seed: {config.seed}")
    logger.info(f"Log level: {log_level}")
    
    # Set seed
    set_seed(config.seed)
    
    # Check CUDA availability
    if config.device == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA not available, falling back to CPU")
        config.device = "cpu"
    
    if torch.cuda.is_available():
        logger.info(f"CUDA device: {torch.cuda.get_device_name(0)}")
        props = torch.cuda.get_device_properties(0)
        logger.info(f"CUDA memory: {props.total_memory / 1e9:.1f} GB")
    
    # Save effective config
    config_save_path = Path(config.logging.output_dir) / "config.yaml"
    save_config(config, config_save_path)
    logger.info(f"Saved effective config to {config_save_path}")
    
    # Check data files
    try:
        check_data_files(config, args.mode)
    except FileNotFoundError as e:
        logger.error(str(e))
        sys.exit(1)
    
    # Run training based on mode
    try:
        if args.mode == "sft":
            run_sft(config)
        
        elif args.mode == "grpo":
            sft_checkpoint = getattr(config.logging, "resume_from_checkpoint", None)
            if sft_checkpoint:
                logger.info(f"Resuming GRPO from: {sft_checkpoint}")
            run_grpo(config, sft_checkpoint=sft_checkpoint)
        
        elif args.mode == "sft_grpo":
            run_sft_grpo(config)
        
        else:
            logger.error(f"Unknown mode: {args.mode}")
            sys.exit(1)
    
    except KeyboardInterrupt:
        logger.info("Training interrupted by user")
        sys.exit(0)
    
    except Exception as e:
        logger.exception(f"Training failed with error: {e}")
        sys.exit(1)
    
    logger.info("Training completed successfully!")


if __name__ == "__main__":
    main()
