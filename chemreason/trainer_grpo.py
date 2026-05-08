"""
ChemReason-Bench GRPO Trainer Module

Group Relative Policy Optimization (GRPO) training with:
- Multiple generations per prompt for group-relative baselines
- KL divergence regularization against reference model
- Task-specific reward functions
- Optional PPO-style clipping
"""

from __future__ import annotations

import json
import logging
import time
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from tqdm import tqdm
from accelerate import Accelerator
from accelerate.state import AcceleratorState
from accelerate.utils import DistributedType

from .config import TrainConfig, RLConfig
from .data_rl import RLDataBuffer, RLDataset, TASK_TYPES
from .modeling import (
    load_tokenizer,
    load_base_model,
    load_model_with_lora,
    load_checkpoint,
    save_model,
    LogProbComputer,
    compute_kl_divergence,
)
from .rewards import compute_reward, parse_model_output

logger = logging.getLogger(__name__)

ANSWER_BLOCK_RE = re.compile(r"<answer>(.*?)</answer>", re.IGNORECASE | re.DOTALL)


def get_constant_schedule_with_warmup(
    optimizer: torch.optim.Optimizer,
    num_warmup_steps: int,
) -> LambdaLR:
    """
    Create constant learning rate schedule with warmup.
    """
    def lr_lambda(current_step: int) -> float:
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        return 1.0

    return LambdaLR(optimizer, lr_lambda)


class GRPOTrainer:
    """
    Trainer for Group Relative Policy Optimization.

    GRPO generates multiple completions per prompt, computes rewards,
    and uses group-relative advantages for policy gradient updates.
    """

    def __init__(
        self,
        config: TrainConfig,
        policy_model: Optional[nn.Module] = None,
        reference_model: Optional[nn.Module] = None,
        tokenizer: Optional[Any] = None,
        sft_checkpoint: Optional[str] = None,
        parse_fn: Optional[Callable] = None,
    ):
        """
        Initialize GRPO trainer.

        Args:
            config: Full training configuration.
            policy_model: Pre-loaded policy model (will load from config if None).
            reference_model: Pre-loaded reference model (will load from config if None).
            tokenizer: Pre-loaded tokenizer.
            sft_checkpoint: Path to SFT checkpoint to initialize from.
            parse_fn: Custom parsing function. If None, uses rewards.parse_model_output.
        """
        self.config = config
        self.rl_config: RLConfig = config.rl
        self.model_config = config.model
        self.data_config = config.data
        self.log_config = config.logging

        if self.rl_config.bf16:
            mp = "bf16"
        elif self.rl_config.fp16:
            mp = "fp16"
        else:
            mp = "no"

        force_cpu = (getattr(config, "device", None) == "cpu")

        self.accelerator = Accelerator(cpu=force_cpu)
        self.device = self.accelerator.device

        state = self.accelerator.state
        print("distributed_type =", getattr(state, "distributed_type", None))

        mp_eff = getattr(self.accelerator.state, "mixed_precision", mp)
        self.use_amp = (mp_eff != "no")

        self.use_amp = mp != "no" and torch.cuda.is_available()
        self.amp_dtype = (
            torch.float16 if mp == "fp16"
            else torch.bfloat16 if mp == "bf16"
            else torch.float32
        )

        if (self.rl_config.fp16 or self.rl_config.bf16) and not torch.cuda.is_available():
            logger.warning(
                "RL config has fp16/bf16 enabled but CUDA is not available. "
                "Falling back to full precision RL training."
            )

        # ---------- Set up output directories (per-run subdir) ----------
        root_dir = Path(self.log_config.output_dir) / "grpo"

        run_name = getattr(self.log_config, "run_name", None)
        timestamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())

        if run_name:
            subdir = f"run_{timestamp}_{run_name}"
        else:
            subdir = f"run_{timestamp}"

        self.output_dir = root_dir / subdir
        self.output_dir.mkdir(parents=True, exist_ok=True)

        logger.info(f"[GRPO] Output directory for this run: {self.output_dir}")

        # Parsing function
        self.parse_fn = parse_fn or parse_model_output

        # ------------------ Tokenizer loading ------------------
        if tokenizer is None:
            tokenizer_source = (
                sft_checkpoint
                or self.model_config.tokenizer_name
                or self.model_config.base_model_name
            )
            self.tokenizer = load_tokenizer(
                tokenizer_source,
                trust_remote_code=self.model_config.trust_remote_code,
                padding_side="left",  # Left padding for generation
            )
        else:
            self.tokenizer = tokenizer
            self.tokenizer.padding_side = "left"

        # ------------------ Model loading ------------------
        self.policy_model, self.reference_model = self._load_models(
            policy_model, reference_model, sft_checkpoint
        )

        # Track if using LoRA
        self.is_lora = self.model_config.use_lora

        self.reference_model.to(self.device)

        # Set up data buffer
        self.train_buffer = RLDataBuffer(
            data_path=self.data_config.rl_train_path,
            batch_size=self.rl_config.batch_size,
            seed=config.seed + self.accelerator.process_index,
        )

        self.eval_dataset = RLDataset(
            data_path=self.data_config.rl_dev_path,
        )

        # self.policy_logprob = LogProbComputer(self.policy_model, self.tokenizer)
        # self.ref_logprob = LogProbComputer(self.reference_model, self.tokenizer)

        # Set up optimizer
        self.optimizer = self._create_optimizer()
        self.scheduler = get_constant_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=self.rl_config.warmup_steps,
        )

        # ------------------ Accelerate: wrap model/optimizer/scheduler ------------------
        (
            self.policy_model,
            self.optimizer,
            self.scheduler,
        ) = self.accelerator.prepare(
            self.policy_model,
            self.optimizer,
            self.scheduler,
        )
        self.policy_model_for_generate = self.accelerator.unwrap_model(self.policy_model)

        # Training state
        self.global_step = 0
        self.best_eval_reward = -float("inf")

        # Metrics tracking
        self.metrics_history: list[dict[str, Any]] = []

        logger.info("GRPO Trainer initialized")
        logger.info(f"  Device: {self.device}")
        logger.info(f"  Train samples: {len(self.train_buffer)}")
        logger.info(f"  Eval samples: {len(self.eval_dataset)}")
        logger.info(f"  Generations per sample: {self.rl_config.num_generations_per_sample}")
        logger.info(f"  KL beta: {self.rl_config.kl_beta}")
        logger.info(f"  AMP enabled: {self.use_amp} (dtype={self.amp_dtype})")

    def compute_logprobs_for_batch(
        self,
        prompts: list[str],
        completions: list[str],
        model: nn.Module,
    ) -> torch.Tensor:
        """
        Compute the average log probabilities of all responses in a batch.
        """
        # Concatenate the text and tokenize it
        texts = [p + c for p, c in zip(prompts, completions)]
        encodings = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.rl_config.max_prompt_length + self.rl_config.max_generation_length,
        ).to(self.device)
        
        input_ids = encodings["input_ids"]
        attention_mask = encodings["attention_mask"]

        # Forward pass
        with torch.cuda.amp.autocast(enabled=self.use_amp, dtype=self.amp_dtype):
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        
        logits = outputs.logits[:, :-1, :]  # [Batch, SeqLen-1, Vocab]
        labels = input_ids[:, 1:]           # [Batch, SeqLen-1]
        
        # Compute log probabilities for all positions
        log_probs = F.log_softmax(logits, dim=-1)
        per_token_logprobs = log_probs.gather(dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)

        # Key point: construct a mask that keeps only the <answer>...</answer> part
        
        # Compute the length of each prompt
        prompt_encodings = self.tokenizer(prompts, padding=True, return_tensors="pt", truncation=True, max_length=self.rl_config.max_prompt_length)
        prompt_lens = prompt_encodings["attention_mask"].to(self.device).sum(dim=1)

        # Construct the mask: only count the part after the prompt and before padding
        loss_mask = torch.zeros_like(per_token_logprobs)
        for i, p_len in enumerate(prompt_lens):
            # Simplified version: from the end of the prompt to the actual end of the sequence
            # Advanced version: regex can be used here to locate the token index of <answer>
            actual_end = attention_mask[i].sum() - 1
            loss_mask[i, p_len-1 : actual_end] = 1.0

        # Compute the average
        # (per_token_logprobs * loss_mask).sum(dim=1) gives the total logprob of each sample
        # loss_mask.sum(dim=1) gives the number of valid tokens in each sample
        batch_logprobs = (per_token_logprobs * loss_mask).sum(dim=1) / loss_mask.sum(dim=1).clamp(min=1)
        
        return batch_logprobs


    def _load_models(
        self,
        policy_model: Optional[nn.Module],
        reference_model: Optional[nn.Module],
        sft_checkpoint: Optional[str],
    ) -> tuple[nn.Module, nn.Module]:
        """
        Load policy and reference models.

        - LoRA scenario: policy uses a LoRA model; reference is a separately loaded base model.
        - Full fine-tune: reference is a deep copy of policy and then frozen.
        """
        if policy_model is not None and reference_model is not None:
            return policy_model, reference_model

        # ---------- Load policy_model ----------
        if sft_checkpoint:
            logger.info(f"Loading policy model from SFT checkpoint: {sft_checkpoint}")
            policy_model, _ = load_checkpoint(
                checkpoint_path=sft_checkpoint,
                model_name_or_path=self.model_config.base_model_name,
                torch_dtype=self.model_config.torch_dtype,
                trust_remote_code=self.model_config.trust_remote_code,
                is_lora=self.model_config.use_lora,
            )
        else:
            if self.model_config.use_lora:
                logger.info("Loading policy model with LoRA from base model")
                policy_model, _ = load_model_with_lora(
                    model_name_or_path=self.model_config.base_model_name,
                    torch_dtype=self.model_config.torch_dtype,
                    trust_remote_code=self.model_config.trust_remote_code,
                    attn_implementation=self.model_config.attn_implementation,
                    lora_r=self.model_config.lora_r,
                    lora_alpha=self.model_config.lora_alpha,
                    lora_dropout=self.model_config.lora_dropout,
                    lora_target_modules=self.model_config.lora_target_modules,
                    use_gradient_checkpointing=False,
                )
            else:
                logger.info("Loading full policy model (no LoRA)")
                policy_model = load_base_model(
                    model_name_or_path=self.model_config.base_model_name,
                    torch_dtype=self.model_config.torch_dtype,
                    trust_remote_code=self.model_config.trust_remote_code,
                    attn_implementation=self.model_config.attn_implementation,
                    use_gradient_checkpointing=False,
                )
        if hasattr(policy_model, "config") and hasattr(policy_model.config, "use_cache"):
            policy_model.config.use_cache = True

        # ---------- Construct reference_model ----------
        if self.model_config.use_lora:
            logger.info("Loading separate base model as reference model (LoRA case)")
            reference_model = load_base_model(
                model_name_or_path=self.model_config.base_model_name,
                torch_dtype=self.model_config.torch_dtype,
                trust_remote_code=self.model_config.trust_remote_code,
                attn_implementation=self.model_config.attn_implementation,
                use_gradient_checkpointing=False,
            )
        else:
            import copy
            logger.info("Cloning policy model as reference model (full fine-tune case)")
            reference_model = copy.deepcopy(policy_model)

        # Freeze reference parameters and keep in eval mode
        for param in reference_model.parameters():
            param.requires_grad = False
        reference_model.eval()

        # ---------- Explicitly set trainable parameters for policy_model ----------
        total_params = sum(p.numel() for p in policy_model.parameters())
        if self.model_config.use_lora:
            trainable_params = 0
            for name, param in policy_model.named_parameters():
                if "lora_" in name.lower():
                    param.requires_grad = True
                    trainable_params += param.numel()
                else:
                    param.requires_grad = False
            logger.info(
                f"[GRPO] LoRA trainable params: {trainable_params:,} "
                f"({100 * trainable_params / max(total_params, 1):.4f}% of total)"
            )
        else:
            trainable_params = sum(
                p.numel() for p in policy_model.parameters() if p.requires_grad
            )
            logger.info(
                f"[GRPO] Full-model trainable params: {trainable_params:,} "
                f"({100 * trainable_params / max(total_params, 1):.4f}% of total)"
            )

        return policy_model, reference_model

    def _create_optimizer(self) -> torch.optim.Optimizer:
        """Create optimizer for policy model."""
        params = [p for p in self.policy_model.parameters() if p.requires_grad]

        if not params:
            raise RuntimeError(
                "No trainable parameters found in policy_model for GRPO. "
                "Check LoRA / requires_grad settings in _load_models()."
            )

        trainable = sum(p.numel() for p in params)
        logger.info(f"[GRPO] Optimizer will update {trainable:,} parameters.")

        optimizer = AdamW(
            params,
            lr=self.rl_config.learning_rate,
            betas=(0.9, 0.999),
            eps=1e-8,
        )

        return optimizer

    @torch.no_grad()
    def generate_completions(
        self,
        prompts: list[str],
        num_generations: int = 1,
    ) -> list[list[str]]:
        """
        Batched generation:
        - Generate num_generations completions for the whole batch at once.
        - Use num_return_sequences to maximize GPU utilization.
        """
        self.policy_model.eval()

        batch_size = len(prompts)
        num_generations = max(1, num_generations)

        # Batch tokenize
        enc = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.rl_config.max_prompt_length,
        )
        input_ids = enc["input_ids"].to(self.device)
        attention_mask = enc["attention_mask"].to(self.device)

        # True prompt length per sample = count of non-zero values in attention_mask
        prompt_lens = attention_mask.sum(dim=1)  # [batch]

        # Multi-sample at once
        model_for_generate = getattr(self, "policy_model_for_generate", self.policy_model)
        if not hasattr(model_for_generate, "generate") and hasattr(model_for_generate, "module"):
            model_for_generate = model_for_generate.module

        with self.accelerator.autocast():
            outputs = model_for_generate.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=self.rl_config.max_generation_length,
                do_sample=True,
                temperature=self.rl_config.temperature,
                top_p=self.rl_config.top_p,
                top_k=self.rl_config.top_k,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                use_cache=True,
                # ✅ Key line: let HF return batch_size * num_generations sequences
                num_return_sequences=num_generations,
            )

        # Now outputs shape is indeed [batch_size * num_generations, seq_len]
        seq_len = outputs.size(1)
        outputs = outputs.view(batch_size, num_generations, seq_len)

        # Cut off prompt part per sample, keep only completion
        all_completions: list[list[str]] = [[] for _ in range(batch_size)]
        for i in range(batch_size):
            p_len = int(prompt_lens[i].item())
            for j in range(num_generations):
                seq_ids = outputs[i, j]
                gen_ids = seq_ids[p_len:]  # remove prompt tokens
                text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
                all_completions[i].append(text.strip())

        return all_completions


    def compute_rewards_for_batch(
        self,
        samples: list[dict],
        completions: list[list[str]],
    ) -> list[list[float]]:
        """
        Compute rewards for all completions.

        Args:
            samples: List of sample dicts with ground_truth.
            completions: List of lists of completion strings.

        Returns:
            List of lists of reward values.
        """
        all_rewards: list[list[float]] = []

        for sample, sample_completions in zip(samples, completions):
            rewards: list[float] = []
            for completion in sample_completions:
                try:
                    prediction = self.parse_fn(sample, completion)
                    reward = compute_reward(sample, prediction)
                except Exception as e:
                    logger.debug(f"Reward computation error: {e}")
                    reward = 0.0
                rewards.append(reward)
            all_rewards.append(rewards)

        return all_rewards

    def _extract_answer_span_ids(
        self,
        prompt: str,
        completion: str,
    ) -> tuple[torch.Tensor, torch.Tensor, int, int]:
        """
        Returns:
            input_ids, attention_mask, start_idx, end_idx

        start_idx / end_idx are slice indices in token_log_probs dimension:
        - token_log_probs[i] corresponds to logprob for predicting token[i+1]
        - If <answer>...</answer> is found, accumulate logprob only over answer span
        - If not found, fallback to original behavior: all tokens after prompt_len
        """
        max_prompt_len = self.rl_config.max_prompt_length
        max_total_len = self.rl_config.max_prompt_length + self.rl_config.max_generation_length

        m = ANSWER_BLOCK_RE.search(completion)
        if not m:
            # Fallback: full completion segment
            full = self.tokenizer(
                prompt + completion,
                return_tensors="pt",
                truncation=True,
                max_length=max_total_len,
            )
            prompt_enc = self.tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=max_prompt_len,
            )
            prompt_len = prompt_enc["input_ids"].size(1)

            input_ids = full["input_ids"].to(self.device)
            attention_mask = full["attention_mask"].to(self.device)
            start_idx = max(0, prompt_len - 1)
            end_idx = input_ids.size(1) - 1
            return input_ids, attention_mask, start_idx, end_idx

        # Normal case: there is an <answer> block
        before = completion[: m.start()]
        answer = m.group(1)
        # Ignore text after </answer>
        text_prefix = prompt + before

        full_all = self.tokenizer(
            text_prefix + answer,
            return_tensors="pt",
            truncation=True,
            max_length=max_total_len,
        )
        input_ids = full_all["input_ids"].to(self.device)
        attention_mask = full_all["attention_mask"].to(self.device)

        prefix_enc = self.tokenizer(
            text_prefix,
            return_tensors="pt",
            truncation=True,
            max_length=max_total_len,
        )
        prefix_len = prefix_enc["input_ids"].size(1)
        seq_len = input_ids.size(1)

        start_idx = max(0, prefix_len - 1)
        end_idx = seq_len - 1
        return input_ids, attention_mask, start_idx, end_idx

    def compute_logprobs_for_sequence(
        self,
        prompt: str,
        completion: str,
        model: nn.Module,
    ) -> torch.Tensor:
        """
        Compute log probabilities for a completion given a prompt.

        Accumulate logprob only over tokens in <answer>...</answer> span.
        If no <answer>, fall back to full completion (tokens after prompt_len).
        """
        input_ids, attention_mask, start_idx, end_idx = self._extract_answer_span_ids(
            prompt, completion
        )

        with torch.cuda.amp.autocast(enabled=self.use_amp, dtype=self.amp_dtype):
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                return_dict=True,
            )

        logits = outputs.logits  # [1, seq_len, vocab]

        # logits[i] predicts token[i+1]
        shift_logits = logits[:, :-1, :]
        shift_labels = input_ids[:, 1:]

        log_probs = F.log_softmax(shift_logits, dim=-1)
        token_log_probs = log_probs.gather(
            dim=-1,
            index=shift_labels.unsqueeze(-1)
        ).squeeze(-1)  # [1, seq_len-1]

        seq_lp_len = token_log_probs.size(1)
        if seq_lp_len == 0:
            return token_log_probs.sum()

        # Prevent out-of-bounds: clamp slice range to [0, seq_lp_len-1]
        start = min(max(start_idx, 0), seq_lp_len - 1)
        end = min(max(end_idx, start), seq_lp_len - 1)

        completion_log_probs = token_log_probs[:, start : end + 1]
        num_tokens = completion_log_probs.size(1)

        if num_tokens == 0:
            return completion_log_probs.sum()

        # Return average logprob, not total
        return completion_log_probs.sum() / num_tokens

    def train_step(self, samples: list[dict]) -> dict[str, float]:
        """
        Execute a single GRPO training step.

        Args:
            samples: Batch of sample dicts.

        Returns:
            Dict with loss and metrics.
        """
        self.policy_model.train()

        # Generate completions for all samples
        prompts = [s["input"] for s in samples]
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.time()
        completions = self.generate_completions(
            prompts,
            num_generations=self.rl_config.num_generations_per_sample,
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t1 = time.time()

        # Compute raw rewards
        rewards = self.compute_rewards_for_batch(samples, completions)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t2 = time.time()

        # ------------------------------------------------------------------
        # Advantage computation:
        #   1) Do z-score normalization by task_type (per-task mean / std)
        #   2) Apply a per-sample group baseline (subtract sample mean)
        # ------------------------------------------------------------------
        task_types = [s["task_type"] for s in samples]
        task_to_vals: dict[str, list[float]] = defaultdict(list)
        for t, sample_rewards in zip(task_types, rewards):
            task_to_vals[t].extend(sample_rewards)

        task_stats: dict[str, tuple[float, float]] = {}
        for t, vals in task_to_vals.items():
            if not vals:
                task_stats[t] = (0.0, 1.0)
                continue
            mean_t = sum(vals) / len(vals)
            var_t = sum((x - mean_t) ** 2 for x in vals) / len(vals)
            std_t = (var_t ** 0.5)
            if std_t < 1e-4:   # Threshold can be tuned by experience, e.g. 1e-3 or 1e-2
                std_t = 1.0
            task_stats[t] = (mean_t, std_t)

        advantages: list[list[float]] = []
        for sample, sample_rewards in zip(samples, rewards):
            t = sample["task_type"]
            mean_t, std_t = task_stats.get(t, (0.0, 1.0))
            # z-score normalization
            norm_rewards = [(r - mean_t) / std_t for r in sample_rewards]
            # group-relative baseline
            baseline = sum(norm_rewards) / len(norm_rewards)
            sample_advantages = [nr - baseline for nr in norm_rewards]
            advantages.append(sample_advantages)

        # Flatten for loss computation
        flat_data: list[dict[str, Any]] = []
        for sample, sample_completions, sample_advantages in zip(
            samples, completions, advantages
        ):
            prompt = sample["input"]
            for completion, advantage in zip(sample_completions, sample_advantages):
                flat_data.append({
                    "prompt": prompt,
                    "completion": completion,
                    "advantage": advantage,
                })

        # Compute policy loss
        total_policy_loss = 0.0
        total_kl = 0.0

        self.optimizer.zero_grad()

        for item in flat_data:
            prompt = item["prompt"]
            completion = item["completion"]
            advantage = item["advantage"]

            # Compute current policy log prob (with gradients)
            current_logprob = self.compute_logprobs_for_sequence(
                prompt, completion, self.policy_model
            )

            # Compute reference log prob (no gradients)
            with torch.no_grad():
                ref_logprob = self.compute_logprobs_for_sequence(
                    prompt, completion, self.reference_model
                )

            # --- Improved KL: use square of log_ratio, always >= 0 ---
            log_ratio = current_logprob - ref_logprob
            approx_kl = 0.5 * (log_ratio ** 2)

            # Record metric: KL is now always >= 0, more intuitive
            total_kl += approx_kl.detach().item()

            advantage_tensor = torch.tensor(
                advantage, device=self.device, dtype=current_logprob.dtype
            )

            if self.rl_config.use_ppo_clip:
                # PPO-style clipping
                log_ratio_pg = current_logprob - ref_logprob
                ratio = torch.exp(log_ratio_pg)
                clip_range = self.rl_config.clip_range

                pg_loss_1 = -advantage_tensor * ratio
                pg_loss_2 = -advantage_tensor * torch.clamp(
                    ratio, 1 - clip_range, 1 + clip_range
                )
                policy_loss = torch.max(pg_loss_1, pg_loss_2)
            else:
                # Simple REINFORCE
                policy_loss = -advantage_tensor * current_logprob

            # Add KL penalty (using improved approx_kl)
            loss = policy_loss + self.rl_config.kl_beta * approx_kl

            # Use Accelerate to handle backward (supports multi-GPU/mixed precision)
            self.accelerator.backward(loss / len(flat_data))
            total_policy_loss += policy_loss.detach().item()


        # Gradient clipping and optimizer step (using accelerator API)
        self.accelerator.clip_grad_norm_(
            self.policy_model.parameters(),
            self.rl_config.max_grad_norm,
        )
        self.optimizer.step()
        self.scheduler.step()
        self.optimizer.zero_grad()
        self.global_step += 1

        # Compute metrics (based on raw reward statistics)
        flat_rewards = [r for sample_rewards in rewards for r in sample_rewards]

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t3 = time.time()

        logger.info(
            f"step {self.global_step}: gen={t1-t0:.2f}s, reward={t2-t1:.2f}s, "
            f"logprob+backward={t3-t2:.2f}s"
        )

        return {
            "policy_loss": total_policy_loss / max(len(flat_data), 1),
            "kl": total_kl / max(len(flat_data), 1),
            "mean_reward": sum(flat_rewards) / max(len(flat_rewards), 1),
            "max_reward": max(flat_rewards) if flat_rewards else 0.0,
            "min_reward": min(flat_rewards) if flat_rewards else 0.0,
        }

    @torch.no_grad()
    def evaluate(self, max_samples: int = 100) -> tuple[dict[str, float], list[dict]]:
        """
        Evaluate on dev set.

        Args:
            max_samples: Maximum samples to evaluate.

        Returns:
            Tuple:
              - metrics dict
              - predictions list
        """
        # if not self.accelerator.is_main_process:
        #     return {
        #         "eval_mean_reward": 0.0,
        #         "eval_max_reward": 0.0,
        #         "eval_min_reward": 0.0,
        #     }, []

        self.policy_model.eval()

        all_samples = list(self.eval_dataset.samples)
        random.Random(self.config.seed).shuffle(all_samples)
        eval_samples = all_samples[:max_samples]

        # Generate single completion per sample
        task_rewards: dict[str, list[float]] = defaultdict(list)
        all_rewards: list[float] = []
        predictions: list[dict[str, Any]] = []

        for sample in tqdm(eval_samples, desc="Evaluating", leave=False):
            prompt = sample["input"]

            completions = self.generate_completions([prompt], num_generations=1)
            completion = completions[0][0]

            try:
                prediction = self.parse_fn(sample, completion)
                reward = compute_reward(sample, prediction)
            except Exception as e:
                logger.debug(f"Eval reward error: {e}")
                prediction = {}
                reward = 0.0

            all_rewards.append(reward)
            task_rewards[sample["task_type"]].append(reward)

            predictions.append({
                "task_id": sample.get("task_id", ""),
                "task_type": sample["task_type"],
                "prediction": prediction,
                "completion": completion,
                "reward": reward,
            })

        # Compute metrics
        metrics: dict[str, float] = {
            "eval_mean_reward": sum(all_rewards) / max(len(all_rewards), 1),
            "eval_max_reward": max(all_rewards) if all_rewards else 0.0,
            "eval_min_reward": min(all_rewards) if all_rewards else 0.0,
        }

        # Per-task metrics
        for task_type, rewards in task_rewards.items():
            metrics[f"eval_reward_{task_type}"] = sum(rewards) / max(len(rewards), 1)

        # return metrics, predictions
        if self.accelerator.is_main_process:
            # Compute metrics
            return metrics, predictions
        else:
            return {}, []  # Non-main processes return empty, but they must still run through generation.

    def save_checkpoint(self, name: str = "checkpoint") -> str:
        """
        Save model checkpoint.

        Args:
            name: Checkpoint name/prefix.

        Returns:
            Path to saved checkpoint.
        """
        if not self.accelerator.is_main_process:
            return ""

        checkpoint_dir = self.output_dir / f"{name}-step{self.global_step}"

        # Unwrap the Accelerate/DDP wrapper
        model_to_save = self.accelerator.unwrap_model(self.policy_model)

        save_model(
            model_to_save,
            self.tokenizer,
            checkpoint_dir,
            is_lora=self.is_lora,
        )

        state = {
            "global_step": self.global_step,
            "best_eval_reward": self.best_eval_reward,
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
        }
        torch.save(state, checkpoint_dir / "training_state.pt")

        with open(checkpoint_dir / "metrics_history.json", "w") as f:
            json.dump(self.metrics_history, f, indent=2)

        logger.info(f"Saved checkpoint to {checkpoint_dir}")
        return str(checkpoint_dir)

    def save_predictions(self, predictions: list[dict], suffix: str = "") -> str:
        """
        Save predictions to JSONL file.

        Args:
            predictions: List of prediction dicts.
            suffix: Filename suffix.

        Returns:
            Path to saved file.
        """
        if not self.accelerator.is_main_process:
            return ""

        filename = f"predictions{suffix}_step{self.global_step}.jsonl"
        filepath = self.output_dir / filename

        with open(filepath, "w", encoding="utf-8") as f:
            for pred in predictions:
                f.write(json.dumps(pred, ensure_ascii=False) + "\n")

        logger.info(f"Saved predictions to {filepath}")
        return str(filepath)

    def train(self) -> str:
        """
        Run full GRPO training loop.

        Returns:
            Path to best checkpoint.
        """
        logger.info("Starting GRPO training...")
        start_time = time.time()

        best_checkpoint_path: Optional[str] = None
        self.train_buffer.shuffle()

        # Only the main process uses tqdm; other ranks use plain range to avoid duplicate progress bars
        if self.accelerator.is_main_process:
            progress_bar = tqdm(
                range(self.rl_config.steps),
                desc="GRPO Training",
            )
        else:
            progress_bar = range(self.rl_config.steps)

        for _ in progress_bar:
            samples = self.train_buffer.get_batch()

            metrics = self.train_step(samples)
            self.metrics_history.append({
                "step": self.global_step,
                **metrics,
            })

            if self.accelerator.is_main_process and (
                self.global_step % self.rl_config.logging_steps == 0
            ):
                lr = self.scheduler.get_last_lr()[0]
                if isinstance(progress_bar, tqdm):
                    progress_bar.set_postfix({
                        "loss": f"{metrics['policy_loss']:.4f}",
                        "reward": f"{metrics['mean_reward']:.4f}",
                        "kl": f"{metrics['kl']:.4f}",
                        "lr": f"{lr:.2e}",
                    })

            if self.global_step % self.rl_config.eval_steps == 0:
                eval_metrics, predictions = self.evaluate()

                if self.accelerator.is_main_process:
                    logger.info(
                        f"Step {self.global_step}: "
                        f"eval_reward={eval_metrics['eval_mean_reward']:.4f}"
                    )

                    for key, value in eval_metrics.items():
                        if key.startswith("eval_reward_"):
                            task = key.replace("eval_reward_", "")
                            logger.info(f"  {task}: {value:.4f}")

                    self.save_predictions(predictions, "_eval")

                    if eval_metrics["eval_mean_reward"] > self.best_eval_reward:
                        self.best_eval_reward = eval_metrics["eval_mean_reward"]
                        best_checkpoint_path = self.save_checkpoint("best")
                        logger.info(f"New best model! Reward: {self.best_eval_reward:.4f}")
            
                # Only main process handles file operations
                if self.accelerator.is_main_process:
                    # save_checkpoint, logger.info, etc.
                    pass
                
                # Important: force all processes to synchronize here to avoid non-main ranks running too far ahead if main writes disk slowly
                self.accelerator.wait_for_everyone()

            if self.global_step % self.rl_config.save_steps == 0:
                self.save_checkpoint("checkpoint")

        eval_metrics, predictions = self.evaluate()

        if self.accelerator.is_main_process:
            logger.info(f"Final eval: reward={eval_metrics['eval_mean_reward']:.4f}")
            final_checkpoint = self.save_checkpoint("final")
            self.save_predictions(predictions, "_final")

            elapsed = time.time() - start_time
            logger.info(f"Training completed in {elapsed / 60:.2f} minutes")
            logger.info(f"Best checkpoint: {best_checkpoint_path}")
        else:
            final_checkpoint = ""

        return best_checkpoint_path or final_checkpoint


def run_grpo_training(
    config: TrainConfig,
    sft_checkpoint: Optional[str] = None,
    parse_fn: Optional[Callable] = None,
) -> str:
    """
    Convenience function to run GRPO training.

    Args:
        config: Training configuration.
        sft_checkpoint: Path to SFT checkpoint.
        parse_fn: Custom parsing function.

    Returns:
        Path to best/final checkpoint.
    """
    trainer = GRPOTrainer(
        config=config,
        sft_checkpoint=sft_checkpoint,
        parse_fn=parse_fn,
    )
    return trainer.train()


if __name__ == "__main__":
    print("GRPO Trainer module loaded successfully")
    print("To run training, use: python -m chemreason.main --config <config.yaml> --mode grpo")
