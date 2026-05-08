#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
ChemReason-Bench: GRPO-style LoRA HF Prediction Script

- Input:  ChemReason-Bench prompts.jsonl (unified benchmark schema)
- Path:   "GRPO-style" prompting, using grpo_unified.build_grpo_prompt()
- Model:  HF causal LM with optional LoRA adapter
- Output: predictions JSONL aligned with the main v2.6 prediction script:
          {"task_id": ..., "task_type": ..., "prediction": {...}}

Key design points:
- Generation path mimics SFT mode (user-only chat, via chat_plain_hf).
- max_new_tokens semantics are aligned with SFT prompt_style="sft":
    * CLI --max_new_tokens > 0  -> use this value for all tasks
    * 0 (default)               -> per-task default:
        - step_completion / rationalization: 256
        - others (ordering / step_validation / condition_validation / contrastive_choice): 128
- probs_mode for contrastive_choice:
    * "onehot" / "uniform" -> use GRPO text generation + parse_grpo_output
    * "lm"                 -> skip generation; use logits scoring under an index-only prompt
- binary_mode for step_validation / condition_validation:
    * "gen" -> GRPO generation + parser (YES/NO text)
    * "lm"  -> skip generation; use logits scoring under YES/NO-only prompt
"""

import os
import json
import argparse
from typing import Any, Dict, Iterable, List, Optional

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM  # type: ignore
from peft import PeftModel  # type: ignore

import chemreason.grpo_unified as grpo


SYSTEM_PROMPT = (
    "You are a careful chem lab assistant. "
    "Return JSON ONLY, matching the requested keys exactly. "
    "Do not include explanations or extra keys."
)


# ---------------- I/O helpers ----------------

def read_jsonl(path: str) -> Iterable[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            try:
                obj = json.loads(ln)
            except Exception:
                continue
            if isinstance(obj, dict):
                yield obj


# ---------------- HF + LoRA loading (copied from SFT script) ----------------

def _resolve_dtype(name: str) -> torch.dtype:
    name = (name or "").lower()
    if name in ("bf16", "bfloat16"):
        return torch.bfloat16
    if name in ("fp16", "float16", "half"):
        return torch.float16
    if name in ("fp32", "float32", "full"):
        return torch.float32
    return torch.bfloat16

def load_lora_model_and_tokenizer(
    base_model: str,
    adapter_sft: Optional[str],
    adapter_grpo: Optional[str],
    device: str = "cuda",
    dtype: str = "bf16",
):
    torch_dtype = _resolve_dtype(dtype)

    tok_path = base_model
    for ad in [adapter_grpo, adapter_sft]:
        if ad and os.path.isdir(ad):
            has_tok = any(os.path.exists(os.path.join(ad, f)) for f in [
                "tokenizer.json", "tokenizer.model", "tokenizer_config.json",
                "special_tokens_map.json", "vocab.json", "merges.txt",
            ])
            if has_tok:
                tok_path = ad
                break

    tokenizer = AutoTokenizer.from_pretrained(tok_path, trust_remote_code=True)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    if device == "cuda" and not torch.cuda.is_available():
        print("[warn] CUDA not available, falling back to CPU")
        device = "cpu"

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch_dtype,
        device_map="auto" if device == "cuda" else None,
        trust_remote_code=True,
    )

    # 1) base + SFT
    if adapter_sft:
        print(f"[info] Loading SFT LoRA adapter from: {adapter_sft}")
        model = PeftModel.from_pretrained(model, adapter_sft)
        try:
            model = model.merge_and_unload()
            print("[info] SFT LoRA merged into base model.")
        except Exception:
            print("[warn] SFT merge_and_unload() failed; keep PeftModel wrapper.")

    # 2) (base+SFT) + GRPO
    if adapter_grpo:
        print(f"[info] Loading GRPO LoRA adapter from: {adapter_grpo}")
        model = PeftModel.from_pretrained(model, adapter_grpo)
        try:
            model = model.merge_and_unload()
            print("[info] GRPO LoRA merged into model.")
        except Exception:
            print("[warn] GRPO merge_and_unload() failed; keep PeftModel wrapper.")

    if device == "cpu":
        model = model.to("cpu")
    model.eval()
    return tokenizer, model

# ---------------- Chat helpers (copied from SFT script) ----------------

def _has_chat_template(tokenizer) -> bool:
    tmpl = getattr(tokenizer, "chat_template", None)
    if tmpl is None:
        return False
    try:
        return bool(str(tmpl).strip())
    except Exception:
        return False


def _build_chat_text_json_mode(tokenizer, sys_prompt: str, user_prompt: str) -> str:
    merged_default = (sys_prompt.strip() + "\n\n" + user_prompt).strip()

    if hasattr(tokenizer, "apply_chat_template") and _has_chat_template(tokenizer):
        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ]
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            fallback_messages = [
                {"role": "user", "content": merged_default},
            ]
            try:
                return tokenizer.apply_chat_template(
                    fallback_messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception:
                pass

    return merged_default


def _build_chat_text_sft_mode(tokenizer, user_prompt: str) -> str:
    if hasattr(tokenizer, "apply_chat_template") and _has_chat_template(tokenizer):
        messages = [{"role": "user", "content": user_prompt}]
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            pass
    return user_prompt


def chat_plain_hf(
    tokenizer,
    model,
    user_prompt: str,
    max_tokens: int,
    temperature: float = 0.0,
) -> str:
    """
    SFT/GRPO mode:
      - If tokenizer has a usable chat_template, send a single user message;
      - otherwise fall back to plain text (user_prompt).
    """
    text = _build_chat_text_sft_mode(tokenizer, user_prompt)

    inputs = tokenizer(text, return_tensors="pt")
    input_ids = inputs["input_ids"].to(model.device)
    attention_mask = inputs.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(model.device)

    gen_kwargs = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "max_new_tokens": max_tokens,
        "pad_token_id": tokenizer.eos_token_id or tokenizer.pad_token_id,
    }
    if temperature and temperature > 0.0:
        gen_kwargs.update(do_sample=True, temperature=float(temperature), top_p=0.95)
    else:
        gen_kwargs.update(do_sample=False)

    with torch.no_grad():
        outputs = model.generate(**gen_kwargs)

    gen_ids = outputs[0, input_ids.shape[1]:]
    txt = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    return txt

# ---------------- LM-only prompt builders & helpers (copied from SFT script) ----------------

def prompt_contrastive_index_only(r: Dict[str, Any]) -> str:
    opts = r.get("options") or []
    legend = r.get("legend", {})
    lines = [f"{i}: {o}" for i, o in enumerate(opts)]
    return f"""Context:
{r.get('context','')}

Question: {r.get('question','')}

Options (choose the best index):
{chr(10).join(lines)}

Legend (placeholders):
{json.dumps(legend, ensure_ascii=False)}

Respond with ONLY the integer index (0 to {max(0, len(opts)-1)}). No JSON. No extra text.
"""

def prompt_binary_yesno_only(r: Dict[str, Any], task_name: str) -> str:
    legend = r.get("legend", {})
    return f"""Context:
{r.get('context','')}

Question: {r.get('question','')}

Legend (placeholders):
{json.dumps(legend, ensure_ascii=False)}

Respond with ONLY one token: YES or NO. No JSON. No extra text.
"""

def _lm_binary_prob_yes_from_prompt_ids(
    model,
    tokenizer,
    prompt_ids: torch.Tensor,
    device: torch.device,
    eps: float = 1e-12,
) -> float:
    prompt_ids = prompt_ids.to(device)
    with torch.inference_mode():
        out = model(input_ids=prompt_ids)
        logits = out.logits[0, -1, :]
        p_vocab = torch.softmax(logits, dim=-1)

    def mass_for_variants(variants: List[str]) -> float:
        tids = set()
        for v in variants:
            ids = tokenizer.encode(v, add_special_tokens=False)
            if ids:
                tids.add(int(ids[0]))
        return float(sum(p_vocab[tid].item() for tid in tids))

    yes_mass = mass_for_variants(["YES", " YES", "\nYES", "Y", " Y", "\nY"])
    no_mass  = mass_for_variants(["NO",  " NO",  "\nNO",  "N", " N", "\nN"])

    denom = yes_mass + no_mass
    if denom <= 0:
        return 0.5
    return float((yes_mass + eps) / (denom + 2 * eps))


def _lm_choice_probs_from_prompt_ids(
    model,
    tokenizer,
    prompt_ids: torch.Tensor,
    num_options: int,
    device: torch.device,
    eps: float = 1e-12,
) -> List[float]:
    K = int(num_options)
    if K <= 0:
        return []

    prompt_ids = prompt_ids.to(device)
    with torch.inference_mode():
        out = model(input_ids=prompt_ids)
        logits = out.logits[0, -1, :]
        p_vocab = torch.softmax(logits, dim=-1)

    probs: List[float] = []
    for i in range(K):
        variants = [str(i), " " + str(i), "\n" + str(i)]
        token_ids = set()
        for v in variants:
            ids = tokenizer.encode(v, add_special_tokens=False)
            if ids:
                token_ids.add(int(ids[0]))
        mass = 0.0
        for tid in token_ids:
            mass += float(p_vocab[tid].item())
        probs.append(mass + float(eps))

    s = sum(probs)
    return [p / s for p in probs] if s > 0 else [1.0 / K] * K


def post_binary(obj: Dict[str, Any], emit_legacy: bool, threshold: float = 0.5) -> Dict[str, Any]:
    score = obj.get("score", obj.get("prob_positive"))
    try:
        score = float(score)
    except Exception:
        score = 0.5
    score = max(0.0, min(1.0, score))
    label = bool(score >= threshold)
    out = {"score": score, "label": label}
    if emit_legacy:
        out["predicted_label"] = label
        out["prob_positive"] = score
    return out

# ---------------- Schema validation (copied from SFT script) ----------------

def validate_prediction(ttype: str, pred: Dict[str, Any], ordering_key: str) -> None:
    if ttype == "ordering":
        assert ordering_key in pred and isinstance(pred[ordering_key], list)
    elif ttype == "contrastive_choice":
        assert "predicted_option_idx" in pred and isinstance(pred["predicted_option_idx"], int)
        assert "probs" in pred and isinstance(pred["probs"], list)
    elif ttype in ("step_validation", "condition_validation"):
        assert "score" in pred and "label" in pred
    elif ttype == "step_completion":
        assert "action" in pred and "slots" in pred
    elif ttype == "rationalization":
        assert "gold_rationale" in pred and isinstance(pred["gold_rationale"], str)

# ---------------- Main GRPO prediction loop ----------------

def run(args: argparse.Namespace) -> None:
    # tokenizer, model = load_lora_model_and_tokenizer(
    #     base_model=args.base_model,
    #     adapter=args.adapter,
    #     device=args.device,
    #     dtype=args.dtype,
    # )

    tokenizer, model = load_lora_model_and_tokenizer(
        base_model=args.base_model,
        adapter_sft=args.adapter_sft,
        adapter_grpo=args.adapter_grpo,
        device=args.device,
        dtype=args.dtype,
    )


    outdir = os.path.dirname(args.out)
    if outdir:
        os.makedirs(outdir, exist_ok=True)

    n_written = 0
    with open(args.out, "w", encoding="utf-8") as fout:
        for rec in read_jsonl(args.prompts):
            tid = rec.get("task_id")
            ttype = rec.get("task_type")
            if not tid or not ttype:
                continue

            # ---- Binary lm mode: step_validation / condition_validation ----
            if ttype in ("step_validation", "condition_validation") and args.binary_mode == "lm":
                lm_up = prompt_binary_yesno_only(rec, ttype)
                lm_text = _build_chat_text_json_mode(tokenizer, SYSTEM_PROMPT, lm_up)
                prompt_ids = tokenizer(lm_text, return_tensors="pt")["input_ids"]

                score = _lm_binary_prob_yes_from_prompt_ids(
                    model=model,
                    tokenizer=tokenizer,
                    prompt_ids=prompt_ids,
                    device=model.device,
                    eps=args.lm_binary_eps,
                )

                pred = post_binary(
                    {"score": score},
                    emit_legacy=args.emit_legacy_binary,
                    threshold=args.binary_threshold,
                )

                # Schema check + fallback aligned with SFT/JSON: neutral and conservative on failure.
                try:
                    validate_prediction(ttype, pred, args.ordering_key)
                except Exception:
                    score = 0.5
                    label = False  # Conservative fallback: count all failures as incorrect.
                    pred = {"score": score, "label": label}
                    if args.emit_legacy_binary:
                        pred["predicted_label"] = label
                        pred["prob_positive"] = score

                record = {"task_id": tid, "task_type": ttype, "prediction": pred}
                fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                fout.flush()
                n_written += 1
                continue

            # ---------------- LM mode for contrastive_choice (skip generation) ----------------
            if ttype == "contrastive_choice" and args.probs_mode == "lm":
                opts = rec.get("options") or []
                K = len(opts)
                if K <= 0:
                    pred = {"predicted_choice": "", "predicted_option_idx": 0, "probs": []}
                else:
                    lm_up = prompt_contrastive_index_only(rec)
                    lm_text = _build_chat_text_json_mode(tokenizer, SYSTEM_PROMPT, lm_up)
                    prompt_ids = tokenizer(lm_text, return_tensors="pt")["input_ids"]
                    probs = _lm_choice_probs_from_prompt_ids(
                        model=model,
                        tokenizer=tokenizer,
                        prompt_ids=prompt_ids,
                        num_options=K,
                        device=model.device,
                        eps=args.lm_eps,
                    )
                    pred_idx = int(max(range(K), key=lambda i: probs[i]))
                    pred = {
                        "predicted_choice": opts[pred_idx],
                        "predicted_option_idx": pred_idx,
                        "probs": probs,
                    }

                # Schema check + fallback: use a uniform-distribution fallback in the LM branch as well.
                try:
                    validate_prediction(ttype, pred, args.ordering_key)
                except Exception:
                    opts = rec.get("options") or []
                    n = len(opts)
                    if n > 0:
                        probs = [1.0 / n] * n
                        pred = {
                            "predicted_choice": opts[0],
                            "predicted_option_idx": 0,
                            "probs": probs,
                        }
                    else:
                        pred = {"predicted_choice": "", "predicted_option_idx": 0, "probs": []}

                record = {"task_id": tid, "task_type": ttype, "prediction": pred}
                fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                fout.flush()
                n_written += 1
                continue

            # ---------------- Default GRPO generation path for all other cases ----------------
            user_prompt = grpo.build_grpo_prompt(rec)
            if not user_prompt:
                continue

            if args.max_new_tokens > 0:
                max_tok = args.max_new_tokens
            else:
                if ttype in ("step_completion", "rationalization"):
                    max_tok = 256
                else:
                    max_tok = 128

            raw = chat_plain_hf(
                tokenizer=tokenizer,
                model=model,
                user_prompt=user_prompt,
                max_tokens=max_tok,
                temperature=args.temperature,
            )

            pred = grpo.parse_grpo_output(
                rec=rec,
                raw_output=raw,
                ordering_key=args.ordering_key,
                probs_mode=args.probs_mode,
                emit_legacy_binary=args.emit_legacy_binary,
                binary_threshold=args.binary_threshold,
            )

            # Schema check + fallback. This is the key fairness-related adjustment.
            try:
                validate_prediction(ttype, pred, args.ordering_key)
            except Exception:
                if ttype == "ordering":
                    # Do not borrow the gold order on failure; mark it as an invalid prediction directly.
                    pred = {args.ordering_key: []}
                elif ttype == "contrastive_choice":
                    opts = rec.get("options") or []
                    n = len(opts)
                    if n > 0:
                        probs = [1.0 / n] * n  # Uniform fallback distribution.
                        pred = {
                            "predicted_choice": opts[0],
                            "predicted_option_idx": 0,
                            "probs": probs,
                        }
                    else:
                        pred = {"predicted_choice": "", "predicted_option_idx": 0, "probs": []}
                elif ttype in ("step_validation", "condition_validation"):
                    # Align with JSON / SFT behavior: neutral probability + label=False on failure.
                    score = 0.5
                    label = False
                    pred = {"score": score, "label": label}
                    if args.emit_legacy_binary:
                        pred["predicted_label"] = label
                        pred["prob_positive"] = score
                elif ttype == "step_completion":
                    # Do not inject a fake action such as STIR.
                    pred = {"action": "", "slots": {}}
                elif ttype == "rationalization":
                    pred = {"gold_rationale": ""}

            record = {"task_id": tid, "task_type": ttype, "prediction": pred}
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
            fout.flush()

            n_written += 1
            if n_written % 100 == 0:
                print(f"[progress] wrote {n_written} predictions...", flush=True)

    print(f"[info] Done. Wrote {n_written} predictions to {args.out}")


# ---------------- CLI ----------------

def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=(
            "ChemReason-Bench GRPO-style inference (LoRA HF).\n"
            "Takes ChemReason-Bench prompts.jsonl and runs GRPO-style prompts "
            "through a HF causal LM + optional LoRA adapter."
        )
    )

    ap.add_argument(
        "--prompts",
        type=str,
        required=True,
        help="Input JSONL of ChemReason-Bench prompts (unified schema).",
    )
    ap.add_argument(
        "--out",
        type=str,
        required=True,
        help="Output JSONL path for predictions.",
    )
    ap.add_argument(
        "--base_model",
        type=str,
        required=True,
        help="Base HF model name or path.",
    )
    # ap.add_argument(
    #     "--adapter",
    #     type=str,
    #     default=None,
    #     help="Optional LoRA adapter directory (PeftModel).",
    # )

    ap.add_argument(
        "--adapter_sft",
        type=str,
        default=None,
        help="SFT LoRA adapter directory (PeftModel).",
    )
    ap.add_argument(
        "--adapter_grpo",
        type=str,
        default=None,
        help="GRPO LoRA adapter directory (PeftModel).",
    )

    ap.add_argument(
        "--device",
        choices=["cuda", "cpu"],
        default="cuda",
        help="Device for inference.",
    )
    ap.add_argument(
        "--dtype",
        default="bf16",
        choices=["bf16", "fp16", "fp32"],
        help="Compute dtype for model.",
    )
    ap.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature (0 = greedy).",
    )
    ap.add_argument(
        "--max_new_tokens",
        type=int,
        default=0,
        help=(
            "Override per-task default max_new_tokens. "
            "0 (default) = use SFT-style per-task defaults: "
            "256 for step_completion/rationalization; 128 for others."
        ),
    )

    ap.add_argument(
        "--ordering_key",
        choices=["predicted_order", "order"],
        default="predicted_order",
        help="Key to emit for ordering predictions to match evaluator.",
    )

    ap.add_argument(
        "--probs_mode",
        choices=["onehot", "uniform", "lm"],
        default="onehot",
        help=(
            "For contrastive_choice probs. "
            "'onehot'/'uniform' are heuristic. "
            "'lm' computes probs from model logits under an index-only prompt."
        ),
    )

    ap.add_argument(
        "--binary_mode",
        choices=["gen", "lm"],
        default="gen",
        help=(
            "For step_validation/condition_validation: "
            "'gen' parses YES/NO from generated output; "
            "'lm' computes P(YES) from logits on YES/NO-only prompt."
        ),
    )

    ap.add_argument(
        "--lm_eps",
        type=float,
        default=1e-12,
        help="Small epsilon added to lm probs before renormalization (stability).",
    )
    ap.add_argument(
        "--lm_binary_eps",
        type=float,
        default=1e-12,
        help="epsilon prior when YES/NO token mass is missing (lm binary mode).",
    )

    ap.add_argument(
        "--emit_legacy_binary",
        action="store_true",
        help="Also emit predicted_label/prob_positive fields mirroring score/label.",
    )
    ap.add_argument(
        "--binary_threshold",
        type=float,
        default=0.5,
        help="Threshold for score -> label conversion in binary tasks.",
    )

    return ap


if __name__ == "__main__":
    parser = build_argparser()
    args = parser.parse_args()
    run(args)
