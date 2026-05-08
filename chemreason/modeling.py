"""
ChemReason-Bench Modeling Module

Model and tokenizer loading with LoRA support.
Utilities for computing log probabilities of generated sequences.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizer,
    BitsAndBytesConfig,
)

logger = logging.getLogger(__name__)


def get_torch_dtype(dtype_str: str) -> torch.dtype:
    """Convert string dtype to torch.dtype."""
    dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    if dtype_str not in dtype_map:
        raise ValueError(f"Unknown dtype: {dtype_str}. Choose from {list(dtype_map.keys())}")
    return dtype_map[dtype_str]


def load_tokenizer(
    model_name_or_path: str,
    trust_remote_code: bool = True,
    padding_side: str = "left",  # Left padding for generation
) -> PreTrainedTokenizer:
    """
    Load tokenizer with appropriate settings.
    
    Args:
        model_name_or_path: Model name or path.
        trust_remote_code: Whether to trust remote code.
        padding_side: Side for padding tokens.
        
    Returns:
        Configured tokenizer.
    """
    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path,
        trust_remote_code=trust_remote_code,
    )
    
    # Set padding side (left for generation, right for training)
    tokenizer.padding_side = padding_side
    
    # Ensure pad token is set
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    
    logger.info(f"Loaded tokenizer: {model_name_or_path}")
    logger.info(f"  Vocab size: {tokenizer.vocab_size}")
    logger.info(f"  Pad token: {tokenizer.pad_token} (id={tokenizer.pad_token_id})")
    logger.info(f"  EOS token: {tokenizer.eos_token} (id={tokenizer.eos_token_id})")
    
    return tokenizer


def load_base_model(
    model_name_or_path: str,
    torch_dtype: str = "bfloat16",
    trust_remote_code: bool = True,
    # attn_implementation: Optional[str] = "flash_attention_2",
    attn_implementation: Optional[str] = None,
    device_map: str | None = None,
    use_gradient_checkpointing: bool = False,
) -> PreTrainedModel:
    """
    Load base causal language model.
    
    Args:
        model_name_or_path: Model name or path.
        torch_dtype: Data type string.
        trust_remote_code: Whether to trust remote code.
        attn_implementation: Attention implementation to use.
        device_map: Device mapping strategy.
        use_gradient_checkpointing: Whether to enable gradient checkpointing.
        
    Returns:
        Loaded model.
    """
    dtype = get_torch_dtype(torch_dtype)
    
    model_kwargs = {
        "pretrained_model_name_or_path": model_name_or_path,
        "torch_dtype": dtype,
        "trust_remote_code": trust_remote_code,
        "device_map": device_map,
    }
    
    # Add attention implementation if specified and supported
    if attn_implementation:
        try:
            model_kwargs["attn_implementation"] = attn_implementation
        except Exception:
            logger.warning(f"Could not set attn_implementation={attn_implementation}")
    
    model = AutoModelForCausalLM.from_pretrained(**model_kwargs)
    
    if use_gradient_checkpointing:
        model.gradient_checkpointing_enable()
    
    logger.info(f"Loaded model: {model_name_or_path}")
    logger.info(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")
    logger.info(f"  Dtype: {dtype}")
    
    return model


def load_model_with_lora(
    model_name_or_path: str,
    torch_dtype: str = "bfloat16",
    trust_remote_code: bool = True,
    # attn_implementation: Optional[str] = "flash_attention_2",
    attn_implementation: Optional[str] = None,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    lora_target_modules: Optional[list[str]] = None,
    device_map: str | None = None,
    use_gradient_checkpointing: bool = True,
) -> Tuple[PreTrainedModel, Any]:
    """
    Load model with LoRA adapter.
    
    Args:
        model_name_or_path: Model name or path.
        torch_dtype: Data type string.
        trust_remote_code: Whether to trust remote code.
        attn_implementation: Attention implementation.
        lora_r: LoRA rank.
        lora_alpha: LoRA alpha.
        lora_dropout: LoRA dropout.
        lora_target_modules: Modules to apply LoRA to.
        device_map: Device mapping strategy.
        use_gradient_checkpointing: Enable gradient checkpointing.
        
    Returns:
        Tuple of (model, peft_config).
    """
    try:
        from peft import LoraConfig, get_peft_model, TaskType
    except ImportError:
        raise ImportError("peft is required for LoRA. Install with: pip install peft")
    
    # Load base model
    base_model = load_base_model(
        model_name_or_path=model_name_or_path,
        torch_dtype=torch_dtype,
        trust_remote_code=trust_remote_code,
        attn_implementation=attn_implementation,
        device_map=device_map,
        use_gradient_checkpointing=use_gradient_checkpointing,
    )
    
    # Default target modules for common architectures
    if lora_target_modules is None:
        lora_target_modules = [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj"
        ]
    
    # Create LoRA config
    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=lora_target_modules,
        bias="none",
    )
    
    # Apply LoRA
    model = get_peft_model(base_model, peft_config)
    
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    
    logger.info(f"Applied LoRA adapter")
    logger.info(f"  Trainable params: {trainable_params:,} ({100 * trainable_params / total_params:.2f}%)")
    logger.info(f"  LoRA r={lora_r}, alpha={lora_alpha}")
    
    return model, peft_config


def save_model(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    output_dir: str | Path,
    is_lora: bool = False,
) -> None:
    """
    Save model and tokenizer.
    
    Args:
        model: Model to save.
        tokenizer: Tokenizer to save.
        output_dir: Output directory.
        is_lora: Whether model uses LoRA (saves adapter only).
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if is_lora:
        # Save only the adapter
        model.save_pretrained(output_dir)
        logger.info(f"Saved LoRA adapter to {output_dir}")
    else:
        # Save full model
        model.save_pretrained(output_dir)
        logger.info(f"Saved model to {output_dir}")
    
    tokenizer.save_pretrained(output_dir)
    logger.info(f"Saved tokenizer to {output_dir}")


def load_checkpoint(
    checkpoint_path: str | Path,
    model_name_or_path: str,
    torch_dtype: str = "bfloat16",
    trust_remote_code: bool = True,
    is_lora: bool = True,
    device_map: str | None = None,
) -> Tuple[PreTrainedModel, PreTrainedTokenizer]:
    """
    Load model from checkpoint.
    
    Args:
        checkpoint_path: Path to checkpoint.
        model_name_or_path: Original base model name.
        torch_dtype: Data type.
        trust_remote_code: Trust remote code.
        is_lora: Whether checkpoint is LoRA adapter.
        device_map: Device mapping.
        
    Returns:
        Tuple of (model, tokenizer).
    """
    checkpoint_path = Path(checkpoint_path)
    dtype = get_torch_dtype(torch_dtype)
    
    if is_lora:
        try:
            from peft import PeftModel
        except ImportError:
            raise ImportError("peft is required to load LoRA checkpoints")
        
        # Load base model
        base_model = load_base_model(
            model_name_or_path=model_name_or_path,
            torch_dtype=torch_dtype,
            trust_remote_code=trust_remote_code,
            device_map=device_map,
        )
        
        # Load adapter
        model = PeftModel.from_pretrained(base_model, checkpoint_path)
        logger.info(f"Loaded LoRA checkpoint from {checkpoint_path}")
    else:
        model = AutoModelForCausalLM.from_pretrained(
            checkpoint_path,
            torch_dtype=dtype,
            trust_remote_code=trust_remote_code,
            device_map=device_map,
        )
        logger.info(f"Loaded full model checkpoint from {checkpoint_path}")
    
    tokenizer = load_tokenizer(
        str(checkpoint_path),
        trust_remote_code=trust_remote_code,
    )
    
    return model, tokenizer


class LogProbComputer:
    """
    Utility class for computing log probabilities of sequences.
    
    Used in GRPO/PPO training for policy gradient computation.
    """
    
    def __init__(self, model: PreTrainedModel, tokenizer: PreTrainedTokenizer):
        """
        Initialize log probability computer.
        
        Args:
            model: Causal LM model.
            tokenizer: Tokenizer.
        """
        self.model = model
        self.tokenizer = tokenizer
    
    @torch.no_grad()
    def compute_logprobs(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        response_start_idx: int,
    ) -> torch.Tensor:
        """
        Compute log probabilities for response tokens.
        
        Args:
            input_ids: Token IDs [batch, seq_len].
            attention_mask: Attention mask [batch, seq_len].
            response_start_idx: Index where response starts.
            
        Returns:
            Log probabilities for response tokens [batch, response_len].
        """
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        )
        
        logits = outputs.logits  # [batch, seq_len, vocab]
        
        # Shift for next-token prediction
        # logits at position i predicts token at position i+1
        shift_logits = logits[:, :-1, :]  # [batch, seq_len-1, vocab]
        shift_labels = input_ids[:, 1:]   # [batch, seq_len-1]
        
        # Compute log probs
        log_probs = F.log_softmax(shift_logits, dim=-1)
        
        # Gather log probs for actual tokens
        token_log_probs = log_probs.gather(
            dim=-1,
            index=shift_labels.unsqueeze(-1)
        ).squeeze(-1)  # [batch, seq_len-1]
        
        # Extract only response portion (accounting for shift)
        response_log_probs = token_log_probs[:, response_start_idx - 1:]
        
        return response_log_probs
    
    def compute_logprobs_with_grad(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        response_start_idx: int,
    ) -> torch.Tensor:
        """
        Compute log probabilities with gradients enabled.
        
        Same as compute_logprobs but allows backpropagation.
        """
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        )
        
        logits = outputs.logits
        
        shift_logits = logits[:, :-1, :]
        shift_labels = input_ids[:, 1:]
        
        log_probs = F.log_softmax(shift_logits, dim=-1)
        
        token_log_probs = log_probs.gather(
            dim=-1,
            index=shift_labels.unsqueeze(-1)
        ).squeeze(-1)
        
        response_log_probs = token_log_probs[:, response_start_idx - 1:]
        
        return response_log_probs


def compute_kl_divergence(
    current_logprobs: torch.Tensor,
    reference_logprobs: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Compute KL divergence between current and reference log probabilities.
    
    KL(current || reference) = sum(current * (current - reference))
    
    For token-level log probs, this simplifies to:
    KL = sum(exp(current) * (current - reference))
       = sum(current - reference)  (when using log probs directly)
    
    Args:
        current_logprobs: Current policy log probs [batch, seq_len].
        reference_logprobs: Reference policy log probs [batch, seq_len].
        mask: Optional mask for valid positions.
        
    Returns:
        Mean KL divergence (scalar).
    """
    kl = current_logprobs - reference_logprobs
    
    if mask is not None:
        kl = kl * mask
        return kl.sum() / mask.sum().clamp(min=1)
    else:
        return kl.mean()


def generate_with_logprobs(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    prompts: list[str],
    max_new_tokens: int = 512,
    temperature: float = 0.7,
    top_p: float = 0.9,
    top_k: int = 50,
    do_sample: bool = True,
    return_logprobs: bool = True,
) -> dict[str, Any]:
    """
    Generate completions with optional log probability tracking.
    
    Args:
        model: Causal LM model.
        tokenizer: Tokenizer.
        prompts: List of prompt strings.
        max_new_tokens: Maximum tokens to generate.
        temperature: Sampling temperature.
        top_p: Nucleus sampling parameter.
        top_k: Top-k sampling parameter.
        do_sample: Whether to sample (vs greedy).
        return_logprobs: Whether to compute log probabilities.
        
    Returns:
        Dict with:
            - generated_texts: List of generated strings.
            - full_texts: List of prompt + generated strings.
            - input_ids: Tokenized full sequences.
            - prompt_lengths: Length of each prompt.
            - generation_lengths: Length of each generation.
    """
    # Ensure left padding for batch generation
    original_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    
    # Tokenize prompts
    inputs = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
    )
    
    input_ids = inputs["input_ids"].to(model.device)
    attention_mask = inputs["attention_mask"].to(model.device)
    prompt_lengths = attention_mask.sum(dim=1).tolist()
    
    # Generate
    with torch.no_grad():
        outputs = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            temperature=temperature if do_sample else 1.0,
            top_p=top_p if do_sample else 1.0,
            top_k=top_k if do_sample else 0,
            do_sample=do_sample,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            return_dict_in_generate=True,
            output_scores=return_logprobs,
        )
    
    generated_ids = outputs.sequences
    
    # Decode
    full_texts = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
    
    # Extract just the generated parts
    generated_texts = []
    generation_lengths = []
    for i, (full_text, prompt) in enumerate(zip(full_texts, prompts)):
        # Remove prompt from full text
        if full_text.startswith(prompt):
            gen_text = full_text[len(prompt):]
        else:
            # Fallback: decode only generated tokens
            gen_ids = generated_ids[i, prompt_lengths[i]:]
            gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        
        generated_texts.append(gen_text.strip())
        generation_lengths.append(generated_ids.size(1) - prompt_lengths[i])
    
    # Restore padding side
    tokenizer.padding_side = original_padding_side
    
    return {
        "generated_texts": generated_texts,
        "full_texts": full_texts,
        "input_ids": generated_ids,
        "prompt_lengths": prompt_lengths,
        "generation_lengths": generation_lengths,
    }


if __name__ == "__main__":
    # Test model loading
    print("Modeling module loaded successfully")
    print("To test, run with actual model weights.")
