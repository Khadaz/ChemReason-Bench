"""
ChemReason-Bench SFT Trainer Module (multi-GPU / accelerate version)

Supervised fine-tuning training loop with:
- Standard cross-entropy loss with label masking
- Periodic evaluation and checkpointing
- LoRA support
- Mixed precision training
- Multi-GPU / multi-node via HuggingFace Accelerate
"""

from __future__ import annotations

import logging
import math
import time
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from tqdm import tqdm
from accelerate import Accelerator

from .config import TrainConfig, SFTConfig
from .data_sft import create_sft_dataloader
from .modeling import (
    load_tokenizer,
    load_base_model,
    load_model_with_lora,
    save_model,
)

logger = logging.getLogger(__name__)


def get_linear_schedule_with_warmup(
    optimizer: torch.optim.Optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
) -> LambdaLR:
    """
    Create linear learning rate schedule with warmup.
    """
    def lr_lambda(current_step: int) -> float:
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        return max(
            0.0,
            float(num_training_steps - current_step)
            / float(max(1, num_training_steps - num_warmup_steps)),
        )

    return LambdaLR(optimizer, lr_lambda)


class SFTTrainer:
    """
    Trainer for supervised fine-tuning (multi-GPU ready via Accelerate).
    """

    def __init__(
        self,
        config: TrainConfig,
        model: Optional[nn.Module] = None,
        tokenizer: Optional[Any] = None,
    ):
        self.config = config
        self.sft_config: SFTConfig = config.sft
        self.model_config = config.model
        self.data_config = config.data
        self.log_config = config.logging

        mixed_precision = (
            "bf16" if self.sft_config.bf16
            else ("fp16" if self.sft_config.fp16 else "no")
        )
        force_cpu = (getattr(config, "device", None) == "cpu")
        self.accelerator = Accelerator(mixed_precision=mixed_precision, cpu=force_cpu)
        self.device = self.accelerator.device

        root_dir = Path(self.log_config.output_dir) / "sft"

        run_name = getattr(self.log_config, "run_name", None)
        timestamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
        if run_name:
            subdir = f"run_{timestamp}_{run_name}"
        else:
            subdir = f"run_{timestamp}"

        self.output_dir = root_dir / subdir
        if self.accelerator.is_main_process: 
            self.output_dir.mkdir(parents=True, exist_ok=True)
        self.accelerator.wait_for_everyone() 

        if self.accelerator.is_main_process:
            logger.info(f"[SFT] Output directory for this run: {self.output_dir}")

        # -------- Tokenizer --------
        if tokenizer is None:
            tok_name = self.model_config.tokenizer_name or self.model_config.base_model_name
            self.tokenizer = load_tokenizer(
                tok_name,
                trust_remote_code=self.model_config.trust_remote_code,
                padding_side="right",
            )
        else:
            self.tokenizer = tokenizer
            self.tokenizer.padding_side = "right"

        # -------- Model --------
        if model is None:
            self.model, self.peft_config = self._load_model()
        else:
            self.model = model
            self.peft_config = None

        self.is_lora = self.model_config.use_lora

        # -------- Dataloaders --------
        self.train_loader = create_sft_dataloader(
            data_path=self.data_config.sft_train_path,
            tokenizer=self.tokenizer,
            batch_size=self.sft_config.batch_size,
            max_seq_length=self.sft_config.max_seq_length,
            shuffle=True,
            num_workers=self.sft_config.dataloader_num_workers,
        )

        self.eval_loader = create_sft_dataloader(
            data_path=self.data_config.sft_dev_path,
            tokenizer=self.tokenizer,
            batch_size=self.sft_config.batch_size,
            max_seq_length=self.sft_config.max_seq_length,
            shuffle=False,
            num_workers=self.sft_config.dataloader_num_workers,
        )

        # -------- Calculate total steps --------
        num_batches = len(self.train_loader)
        self.steps_per_epoch = math.ceil(
            num_batches / max(1, self.sft_config.gradient_accumulation_steps)
        )
        self.total_steps = self.steps_per_epoch * self.sft_config.epochs
        self.warmup_steps = int(self.total_steps * self.sft_config.warmup_ratio)

        # -------- Optimizer & scheduler --------
        self.optimizer = self._create_optimizer()
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=self.warmup_steps,
            num_training_steps=self.total_steps,
        )

        # -------- Hand over to Accelerate for device / DDP wrapping --------
        (
            self.model,
            self.optimizer,
            self.train_loader,
            self.eval_loader,
            self.scheduler,
        ) = self.accelerator.prepare(
            self.model,
            self.optimizer,
            self.train_loader,
            self.eval_loader,
            self.scheduler,
        )

        # Mixed precision info is only used for logging
        self.use_amp = (mixed_precision != "no")

        self.global_step = 0
        self.best_eval_loss = float("inf")

        if self.accelerator.is_main_process:
            logger.info("SFT Trainer initialized")
            logger.info(f"  Device: {self.device}")
            logger.info(f"  Mixed precision: {mixed_precision}")
            logger.info(f"  Total steps: {self.total_steps}")
            logger.info(f"  Steps per epoch: {self.steps_per_epoch}")
            logger.info(f"  Warmup steps: {self.warmup_steps}")
            logger.info(f"  Train samples: {len(self.train_loader.dataset)}")
            logger.info(f"  Eval samples: {len(self.eval_loader.dataset)}")

    def _load_model(self) -> tuple[nn.Module, Optional[Any]]:
        if self.model_config.use_lora:
            model, peft_config = load_model_with_lora(
                model_name_or_path=self.model_config.base_model_name,
                torch_dtype=self.model_config.torch_dtype,
                trust_remote_code=self.model_config.trust_remote_code,
                attn_implementation=self.model_config.attn_implementation,
                lora_r=self.model_config.lora_r,
                lora_alpha=self.model_config.lora_alpha,
                lora_dropout=self.model_config.lora_dropout,
                lora_target_modules=self.model_config.lora_target_modules,
                use_gradient_checkpointing=True,
            )
            return model, peft_config
        else:
            model = load_base_model(
                model_name_or_path=self.model_config.base_model_name,
                torch_dtype=self.model_config.torch_dtype,
                trust_remote_code=self.model_config.trust_remote_code,
                attn_implementation=self.model_config.attn_implementation,
                use_gradient_checkpointing=True,
            )
            return model, None

    def _create_optimizer(self) -> torch.optim.Optimizer:
        decay_params = []
        no_decay_params = []

        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if "bias" in name or "LayerNorm" in name or "layer_norm" in name:
                no_decay_params.append(param)
            else:
                decay_params.append(param)

        optimizer_grouped_params = [
            {"params": decay_params, "weight_decay": self.sft_config.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ]

        optimizer = AdamW(
            optimizer_grouped_params,
            lr=self.sft_config.learning_rate,
            betas=(0.9, 0.999),
            eps=1e-8,
        )
        return optimizer

    def train_step(self, batch: dict[str, torch.Tensor]) -> float:
        """
        Execute a single micro-step (for gradient accumulation).

        Returns the loss "not divided by grad_accum" for logging.
        """
        self.model.train()

        # Accelerate has already placed the batch on the corresponding device, generally no need to .to(device) again
        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        labels = batch["labels"]

        # Use accelerator.autocast to manage mixed precision
        with self.accelerator.autocast():
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                return_dict=True,
            )
            loss = outputs.loss / self.sft_config.gradient_accumulation_steps

        # Use accelerator.backward to support multi-GPU gradient synchronization
        self.accelerator.backward(loss)

        return loss.item() * self.sft_config.gradient_accumulation_steps

    def optimizer_step(self) -> None:
        """
        Perform a real optimizer step (after accumulating grad_accum micro-steps).
        """
        # Use accelerator.clip_grad_norm_, adapted for DDP parameters
        self.accelerator.clip_grad_norm_(
            self.model.parameters(),
            self.sft_config.max_grad_norm,
        )

        self.optimizer.step()
        self.scheduler.step()
        self.optimizer.zero_grad()
        self.global_step += 1

    @torch.no_grad()
    def evaluate(self) -> dict[str, float]:
        """
        Evaluate on dev set (aggregate loss/token count across processes).
        """
        self.model.eval()

        total_loss = 0.0
        total_tokens = 0

        # Only show tqdm on main process, other processes run normally
        iterator = self.eval_loader
        if self.accelerator.is_main_process:
            iterator = tqdm(self.eval_loader, desc="Evaluating", leave=False)

        for batch in iterator:
            input_ids = batch["input_ids"]
            attention_mask = batch["attention_mask"]
            labels = batch["labels"]

            with self.accelerator.autocast():
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                    return_dict=True,
                )

            valid_tokens = (labels != -100).sum().item()
            total_loss += outputs.loss.item() * valid_tokens
            total_tokens += valid_tokens

        # Aggregate total_loss and total_tokens across processes (sum)
        stats = torch.tensor(
            [total_loss, total_tokens],
            dtype=torch.float64,
            device=self.device,
        )
        stats = self.accelerator.reduce(stats, reduction="sum")
        total_loss = stats[0].item()
        total_tokens = int(stats[1].item())

        avg_loss = total_loss / max(total_tokens, 1)
        perplexity = math.exp(min(avg_loss, 100))

        return {
            "eval_loss": avg_loss,
            "eval_perplexity": perplexity,
        }

    def save_checkpoint(self, name: str = "checkpoint") -> str:
        """
        Save model checkpoint (only main process actually writes to disk).
        """
        if not self.accelerator.is_main_process:
            return ""

        checkpoint_dir = self.output_dir / f"{name}-step{self.global_step}"

        # save_model should only save model weights; same for LoRA
        save_model(
            self.accelerator.unwrap_model(self.model), 
            self.tokenizer,
            checkpoint_dir,
            is_lora=self.is_lora,
        )

        state = {
            "global_step": self.global_step,
            "best_eval_loss": self.best_eval_loss,
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
        }
        torch.save(state, checkpoint_dir / "training_state.pt")

        logger.info(f"Saved checkpoint to {checkpoint_dir}")
        return str(checkpoint_dir)

    def load_checkpoint(self, checkpoint_dir: str) -> None:
        """
        Load training state (note: model itself is handled by modeling.load_*).
        """
        checkpoint_dir = Path(checkpoint_dir)
        state_path = checkpoint_dir / "training_state.pt"
        if not state_path.exists():
            if self.accelerator.is_main_process:
                logger.warning(f"No training_state.pt found in {checkpoint_dir}")
            return

        state = torch.load(state_path, map_location="cpu")
        self.global_step = state["global_step"]
        self.best_eval_loss = state["best_eval_loss"]
        self.optimizer.load_state_dict(state["optimizer_state_dict"])
        self.scheduler.load_state_dict(state["scheduler_state_dict"])

        if self.accelerator.is_main_process:
            logger.info(f"Loaded training state from {state_path}")

    def train(self) -> str:
        """
        Run full training loop.
        """
        if self.accelerator.is_main_process:
            logger.info("Starting SFT training...")
        start_time = time.time()

        accumulation_loss = 0.0
        accumulation_steps = 0
        best_checkpoint_path: Optional[str] = None

        for epoch in range(self.sft_config.epochs):
            if self.accelerator.is_main_process:
                logger.info(f"Epoch {epoch + 1}/{self.sft_config.epochs}")

            # Only main process opens tqdm; other ranks iterate dataloader normally
            iterator = self.train_loader
            if self.accelerator.is_main_process:
                iterator = tqdm(
                    self.train_loader,
                    desc=f"Epoch {epoch + 1}",
                    total=len(self.train_loader),
                )

            for step, batch in enumerate(iterator):
                loss = self.train_step(batch)
                accumulation_loss += loss
                accumulation_steps += 1

                is_update_step = (
                    (accumulation_steps % self.sft_config.gradient_accumulation_steps == 0)
                    or (step + 1 == len(self.train_loader))
                )

                if is_update_step:
                    self.optimizer_step()

                    # Logging (only on main process)
                    if (
                        self.accelerator.is_main_process
                        and self.global_step % self.sft_config.logging_steps == 0
                    ):
                        avg_loss = accumulation_loss / max(accumulation_steps, 1)
                        lr = self.scheduler.get_last_lr()[0]
                        if isinstance(iterator, tqdm):
                            iterator.set_postfix({
                                "loss": f"{avg_loss:.4f}",
                                "lr": f"{lr:.2e}",
                                "step": self.global_step,
                            })
                        accumulation_loss = 0.0
                        accumulation_steps = 0

                    # Evaluation
                    if self.global_step % self.sft_config.eval_steps == 0:
                        eval_metrics = self.evaluate()
                        if self.accelerator.is_main_process:
                            logger.info(
                                f"Step {self.global_step}: "
                                f"eval_loss={eval_metrics['eval_loss']:.4f}, "
                                f"eval_ppl={eval_metrics['eval_perplexity']:.2f}"
                            )

                            if eval_metrics["eval_loss"] < self.best_eval_loss:
                                self.best_eval_loss = eval_metrics["eval_loss"]
                                best_checkpoint_path = self.save_checkpoint("best")
                                logger.info(
                                    f"New best model! Loss: {self.best_eval_loss:.4f}"
                                )

                    # Regular checkpointing
                    if (
                        self.accelerator.is_main_process
                        and self.global_step % self.sft_config.save_steps == 0
                    ):
                        self.save_checkpoint("checkpoint")

        # Final evaluation & checkpoint
        eval_metrics = self.evaluate()
        if self.accelerator.is_main_process:
            logger.info(
                f"Final eval: loss={eval_metrics['eval_loss']:.4f}, "
                f"ppl={eval_metrics['eval_perplexity']:.2f}"
            )
            final_checkpoint = self.save_checkpoint("final")
            elapsed = time.time() - start_time
            logger.info(f"Training completed in {elapsed / 60:.2f} minutes")
            logger.info(f"Best checkpoint: {best_checkpoint_path}")
        else:
            final_checkpoint = ""

        # All processes synchronize, return main process's best / final path
        self.accelerator.wait_for_everyone()
        return best_checkpoint_path or final_checkpoint


def run_sft_training(config: TrainConfig) -> str:
    trainer = SFTTrainer(config)
    return trainer.train()
