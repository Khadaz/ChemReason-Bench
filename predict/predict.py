#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
ChemReason-Bench: Unified Prediction Script (v2.6, LoRA HF version)

- Keep JSON-only inference mode (prompt_style="json")
- Keep SFT-aligned inference mode (prompt_style="sft") using chemreason.sft_unified per-task prompt builders
- NEW (2025-12): probs_mode="lm" for contrastive_choice:
  * Compute probs from model logits (soft distribution) so log_loss becomes comparable across runs.
  * In lm mode for contrastive_choice, we skip text generation and directly score each option index i
    under an index-only prompt.
"""

import os
import re
import json
import math
import argparse
from typing import Any, Dict, Iterable, List, Tuple, Optional
import sys

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# Try import per-task SFT prompt builders (Benchmark -> SFT prompt)
try:
    from chemreason.sft_unified import (
        build_ordering_prompt,
        build_contrastive_choice_prompt,
        build_validation_prompt,
        build_step_completion_prompt,
        build_rationalization_prompt,
    )
except Exception:
    build_ordering_prompt = None
    build_contrastive_choice_prompt = None
    build_validation_prompt = None
    build_step_completion_prompt = None
    build_rationalization_prompt = None


# ---------------- Config / Constants ----------------

ALLOWED_ACTIONS = {
    "ADD","WASH","FILTER","EXTRACT","REFLUX","QUENCH","RECRYSTALLIZE",
    "PARTITION","TRITURATE","YIELD","PH","STIR","CONCENTRATE","MAKESOLUTION",
    "DRYSOLUTION","COLLECTLAYER","SETTEMPERATURE","WAIT","PHASESEPARATION",
    "DRYSOLID","DEGAS","MICROWAVE","SONICATE","COLUMN","DISTILL","EVAPORATE","TRANSFER"
}

SYSTEM_PROMPT = (
    "You are a careful chem lab assistant. "
    "Return JSON ONLY, matching the requested keys exactly. "
    "Do not include explanations or extra keys."
)


# ---------------- I/O helpers (newline-safe JSONL) ----------------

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


def write_jsonl(path: str, rows: Iterable[Dict[str, Any]]) -> None:
    """
    Kept for compatibility (current run() uses streaming writes).
    """
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False))
            f.write("\n")

def debug_write_raw(path: str, payload: Dict[str, Any]) -> None:
    """
    Append one JSON line for debugging (for example, raw binary LM output).
    Ignore write failures so the main flow is unaffected.
    """
    try:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False))
            f.write("\n")
    except Exception:
        pass


# ---------------- HF + LoRA loading ----------------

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
    adapter: Optional[str],
    device: str = "cuda",
    dtype: str = "bf16",
):
    """
    Load base model + optional LoRA adapter, return (tokenizer, model).

    - tokenizer prefers adapter dir (often has chat_template/tokenizer.json)
    - model loaded from base_model, then apply adapter via PeftModel
    """
    torch_dtype = _resolve_dtype(dtype)

    tok_path = base_model
    if adapter and os.path.isdir(adapter):
        # Use the adapter directory only if tokenizer files are actually present.
        has_tok = any(os.path.exists(os.path.join(adapter, f)) for f in [
            "tokenizer.json", "tokenizer.model", "tokenizer_config.json",
            "special_tokens_map.json", "vocab.json", "merges.txt",
        ])
        if has_tok:
            tok_path = adapter

    tokenizer = AutoTokenizer.from_pretrained(
        tok_path,
        trust_remote_code=True,
    )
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

    if adapter:
        print(f"[info] Loading LoRA adapter from: {adapter}")
        model = PeftModel.from_pretrained(model, adapter)
        try:
            model = model.merge_and_unload()
            print("[info] LoRA weights merged into base model.")
        except Exception:
            print("[info] merge_and_unload() failed; keep PeftModel wrapper.")

    if device == "cpu":
        model = model.to("cpu")

    model.eval()
    return tokenizer, model


# ---------------- HF chat helpers ----------------

def _has_chat_template(tokenizer) -> bool:
    """
    Some tokenizers expose apply_chat_template but have a missing or empty
    chat_template. Treat that as "no chat template" and fall back to plain text.
    """
    tmpl = getattr(tokenizer, "chat_template", None)
    if tmpl is None:
        return False
    try:
        return bool(str(tmpl).strip())
    except Exception:
        return False


def _build_chat_text_json_mode(tokenizer, sys_prompt: str, user_prompt: str) -> str:
    """
    Build a system+user chat prompt for most models.
    - If a usable chat_template exists, prefer apply_chat_template.
    - If the template is missing or errors out, fall back to simple plain text.
    """
    merged_default = (sys_prompt.strip() + "\n\n" + user_prompt).strip()

    # Only try apply_chat_template when a usable template is clearly available.
    if hasattr(tokenizer, "apply_chat_template") and _has_chat_template(tokenizer):
        # 1) Standard system+user messages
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
            # 2) Some models (for example Gemma2) do not support the system role.
            #    Retry with a single user message that includes the system text.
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
                # 3) If that still fails, abandon chat_template and use plain text.
                pass

    # No usable chat_template, or all attempts failed: use plain text directly.
    return merged_default

def _build_chat_text_sft_mode(tokenizer, user_prompt: str) -> str:
    """
    SFT mode:
      - If the tokenizer has a usable chat_template, send a single user message.
      - Otherwise return user_prompt directly, matching the original chat_plain_hf behavior.
    """
    if hasattr(tokenizer, "apply_chat_template") and _has_chat_template(tokenizer):
        messages = [{"role": "user", "content": user_prompt}]
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            # If the template path fails, fall back to plain text.
            pass
    return user_prompt

def chat_json_hf(
    tokenizer,
    model,
    sys_prompt: str,
    user_prompt: str,
    max_tokens: int,
    temperature: float = 0.0,
):
    """
    JSON mode:
    - Build system+user prompt, generate, then extract a JSON object.
    - Support both ```json ... ``` code blocks and a trailing bare { ... } object.
    """
    text = _build_chat_text_json_mode(tokenizer, sys_prompt, user_prompt)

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

    # 1) Prefer ```json ... ``` / ``` ... ``` code blocks first.
    # _CODEBLOCK_RE is defined above as:
    # _CODEBLOCK_RE = re.compile(r"```(?:json|JSON)?\s*([\s\S]*?)```", re.MULTILINE)
    m_cb = _CODEBLOCK_RE.search(txt) if "_CODEBLOCK_RE" in globals() else None
    if m_cb:
        candidate = m_cb.group(1).strip()
    else:
        # 2) Otherwise fall back to the original "last { ... }" logic.
        m = re.search(r"\{[\s\S]*\}\s*$", txt)
        if m:
            candidate = m.group(0).strip()
        else:
            candidate = txt.strip()

    try:
        obj = json.loads(candidate)
        # Return both the parsed JSON object and the cleaned JSON string.
        return obj, candidate
    except Exception:
        # If parsing still fails, keep the raw text in _raw for downstream fallbacks.
        return {"_raw": txt}, txt

def chat_plain_hf(
    tokenizer,
    model,
    user_prompt: str,
    max_tokens: int,
    temperature: float = 0.0,
):
    """
    SFT mode:
    - Feed user-only SFT-aligned prompt, return raw generation text.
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

# ---------------- LM probs for contrastive_choice (logits scoring) ----------------

def prompt_contrastive_index_only(r: Dict[str, Any]) -> str:
    """
    LM-only prompt: ask for BEST option index only (no JSON, no extra text).
    This makes logits-based probs meaningful and consistent across models.
    """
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

def _norm_token(tok: str) -> str:
    # normalize token strings returned by providers (strip spaces/quotes/newlines)
    return str(tok).strip().strip('"').strip("'").strip()


def _lm_binary_prob_yes_from_prompt_ids(
    model,
    tokenizer,
    prompt_ids: torch.Tensor,
    device: torch.device,
    eps: float = 1e-12,
) -> Optional[float]:
    prompt_ids = prompt_ids.to(device)
    with torch.inference_mode():
        out = model(input_ids=prompt_ids)
        logits = out.logits[0, -1, :]          # [V]
    logits_cpu = logits.detach().float().cpu()
    p_vocab = torch.softmax(logits_cpu, dim=-1)

    m_yes = 0.0
    m_no = 0.0
    V = logits_cpu.shape[0]

    for tid in range(V):
        p = float(p_vocab[tid].item())
        if p <= 0.0:
            continue
        tok = tokenizer.decode([tid])
        if tok is None:
            continue
        nt = _norm_token(tok).upper()
        if not nt:
            continue
        if nt == "YES" or nt.endswith("YES"):
            m_yes += p
        elif nt == "NO" or nt.endswith("NO"):
            m_no += p

    # Match API behavior: both sides must be observed.
    if m_yes <= 0.0 or m_no <= 0.0:
        return None

    return float((m_yes + eps) / (m_yes + m_no + 2.0 * eps))

def _lm_choice_probs_from_prompt_ids(
    model,
    tokenizer,
    prompt_ids: torch.Tensor,
    num_options: int,
    device: torch.device,
    eps: float = 1e-12,
) -> Optional[List[float]]:
    prompt_ids = prompt_ids.to(device)
    with torch.inference_mode():
        out = model(input_ids=prompt_ids)
        logits = out.logits[0, -1, :]          # [V]
    logits_cpu = logits.detach().float().cpu()
    p_vocab = torch.softmax(logits_cpu, dim=-1)

    mass = [0.0] * num_options
    seen: set[int] = set()

    # Traverse the full vocab. This is broader than API top_logprobs but semantically aligned.
    V = logits_cpu.shape[0]
    for tid in range(V):
        p = float(p_vocab[tid].item())
        if p <= 0.0:
            continue
        tok = tokenizer.decode([tid])
        if tok is None:
            continue
        nt = _norm_token(tok)   # Reuse the same token normalization logic as the API path.
        if not nt:
            continue
        if not re.fullmatch(r"[0-9]+", nt):
            continue
        i = int(nt)
        if 0 <= i < num_options:
            mass[i] += p
            seen.add(i)

    # Match API behavior: require at least two distinct indices to consider it valid.
    if len(seen) < 2:
        return None

    mass = [m + eps for m in mass]
    s = sum(mass)
    if s <= 0.0:
        return None
    return [m / s for m in mass]

DEFAULT_UCUM = {
    # volume
    "μl":"uL","µl":"uL","ul":"uL","μL":"uL","µL":"uL","ul.":"uL","uL":"uL",
    "ml":"mL","mL":"mL","l":"L","L":"L","liter":"L","litre":"L","ltrs":"L",
    # mass
    "mg":"mg","g":"g","kg":"kg","µg":"ug","μg":"ug","ug":"ug","ng":"ng",
    # amount
    "mol":"mol","mmol":"mmol","µmol":"umol","μmol":"umol","umol":"umol",
    "mole":"mol","moles":"mol",
    # time
    "s":"s","sec":"s","secs":"s","second":"s","seconds":"s",
    "min":"min","mins":"min","minute":"min","minutes":"min",
    "h":"h","hr":"h","hour":"h","hours":"h",
    # temperature
    "°c":"C","c":"C","°f":"F","f":"F","k":"K","C":"C","F":"F","K":"K",
    # concentration
    "m":"M","M":"M","n":"N","N":"N",
}

def norm_unit(u: str) -> str:
    if not isinstance(u, str):
        return u
    key_lower = u.strip().lower()
    return DEFAULT_UCUM.get(key_lower, u.strip())

_AMOUNT_RE = re.compile(r'([0-9]*\.?[0-9]+)\s*([a-zA-Z°µμ]+)')

def parse_amount_blob(s: str) -> Optional[Tuple[float, str]]:
    if not isinstance(s, str):
        return None
    m = _AMOUNT_RE.search(s)
    if not m:
        return None
    val = float(m.group(1))
    unit = norm_unit(m.group(2))
    return val, unit


# ---------------- Legend reverse map / placeholder coercion ----------------

PLACEHOLDER_RE = re.compile(r"\$-?\d+\$")

def _normalize_name(s: str) -> str:
    if not isinstance(s, str):
        return ""
    s = s.lower()
    s = re.sub(r"\([^)]*\)", " ", s)
    s = re.sub(r"[^a-z0-9\+\-\[\]\.,/ ]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def build_legend_maps(legend: Dict[str, str]) -> Tuple[Dict[str, str], Dict[str, str]]:
    id2name: Dict[str, str] = {}
    name2id: Dict[str, str] = {}
    for pid, name in (legend or {}).items():
        if not isinstance(pid, str):
            continue
        if not PLACEHOLDER_RE.fullmatch(pid):
            continue
        id2name[pid] = name
        nn = _normalize_name(name)
        if nn:
            name2id[nn] = pid
    return id2name, name2id

def to_placeholder(val: Any, name2id: Dict[str,str]) -> Any:
    if isinstance(val, str):
        m = PLACEHOLDER_RE.search(val)
        if m:
            return m.group(0)
        nn = _normalize_name(val)
        if nn in name2id:
            return name2id[nn]
    return val

# ---------------- Slot canonicalization for step_completion ----------------

ALIASES_TO_REAGENT = {
    "reactant","substrate","nucleophile","base","acid","solvent","reagent",
    "chemical","chemical_id","with_chemical","wash_with",
    "drying_agent","solid_dry_with","dry_agent","dry_with",
}

SLOT_WHITELIST = {
    "reagent",
    "amount_value","amount_unit",
    "duration_value","duration_unit",
    "temperature_value","temperature_unit",
    "duration_token","temperature_token",
}

TIME_UNITS = {"s","min","h"}
TEMP_UNITS = {"C","F","K"}

def _migrate_amount_to_duration(out: Dict[str, Any]) -> None:
    if out.get("amount_unit") in TIME_UNITS:
        out["duration_value"] = out.get("amount_value")
        out["duration_unit"]  = out.get("amount_unit")
        out.pop("amount_value", None); out.pop("amount_unit", None)

def _sanitize_units(out: Dict[str, Any]) -> None:
    # 1) First flatten the three unit fields into strings (or remove them).
    for k in ("amount_unit", "duration_unit", "temperature_unit"):
        if k not in out:
            continue
        v = out[k]

        # If the model returns a list such as ["mg", "g"], keep the first element.
        if isinstance(v, list):
            v = v[0] if v else ""

        # If it is not a string, try to coerce it; otherwise drop the key.
        if not isinstance(v, str):
            try:
                v = str(v)
            except Exception:
                out.pop(k, None)
                continue

        # Apply the existing unit normalization logic.
        v = norm_unit(v)
        # If norm_unit returns an empty value, drop the key as well.
        if not v:
            out.pop(k, None)
        else:
            out[k] = v

    # 2) Preserve the original amount_unit migration semantics, but ensure unit is str first.
    unit = out.get("amount_unit")
    if unit is None:
        return
    if not isinstance(unit, str):
        # This should already be a string or removed above; keep a defensive check here.
        out.pop("amount_value", None)
        out.pop("amount_unit", None)
        return

    # Keep the original logic: if amount_unit is outside the standard unit set,
    # split handling into three cases.
    if unit not in {"mg","g","kg","ug","ng","uL","mL","L","mol","mmol","umol"}:
        if unit in TIME_UNITS:
            # For example, migrate amount_value/amount_unit into duration_value/duration_unit.
            _migrate_amount_to_duration(out)
        elif unit in TEMP_UNITS:
            # Interpret amount_* as temperature instead.
            out["temperature_value"] = out.get("amount_value")
            out["temperature_unit"] = unit
            out.pop("amount_value", None)
            out.pop("amount_unit", None)
        else:
            # Illegal unit: drop all amount_* fields.
            out.pop("amount_value", None)
            out.pop("amount_unit", None)


def canonicalize_slots(slots: Dict[str, Any], legend: Dict[str,str]) -> Dict[str, Any]:
    slots = dict(slots or {})
    out: Dict[str, Any] = {}
    _, name2id = build_legend_maps(legend)

    for k, v in slots.items():
        key = k
        if isinstance(key, str) and key.lower() in ALIASES_TO_REAGENT:
            key = "reagent"
        out[key] = v

    for k in list(out.keys()):
        if isinstance(k, str) and PLACEHOLDER_RE.fullmatch(k):
            val = out.pop(k)
            out["reagent"] = k
            parsed = parse_amount_blob(str(val))
            if parsed:
                out["amount_value"], out["amount_unit"] = parsed

    for key in list(out.keys()):
        low = key.lower()
        if low in {"amount","volume","mass","quantity","qty","dose"} and isinstance(out[key], str):
            parsed = parse_amount_blob(out[key])
            if parsed:
                out["amount_value"], out["amount_unit"] = parsed
            out.pop(key, None)
        elif low in {"temperature","temp"} and isinstance(out[key], str):
            parsed = parse_amount_blob(out[key])
            if parsed:
                out["temperature_value"], out["temperature_unit"] = parsed
            out.pop(key, None)
        elif low in {"time","duration"} and isinstance(out[key], str):
            parsed = parse_amount_blob(out[key])
            if parsed:
                out["duration_value"], out["duration_unit"] = parsed
            out.pop(key, None)
        elif low in {"settemperature"}:
            parsed = parse_amount_blob(str(out[key]))
            if parsed:
                out["temperature_value"], out["temperature_unit"] = parsed
            out.pop(key, None)

    for rk in list(out.keys()):
        if rk == "reagent" or rk.startswith("reagent_"):
            out[rk] = to_placeholder(out[rk], name2id)

    _sanitize_units(out)
    _migrate_amount_to_duration(out)

    for num_key in ("amount_value","duration_value","temperature_value"):
        if num_key in out:
            try:
                out[num_key] = float(out[num_key])
            except Exception:
                out.pop(num_key, None)

    # temperature tokens are "#..#", duration tokens are "@..@"
    token_found_temp = None
    token_found_dur = None
    for v in list(out.values()):
        if isinstance(v, str):
            m_temp = re.search(r"(#\d+#)", v)
            if m_temp:
                token_found_temp = m_temp.group(1)
            m_dur = re.search(r"(@\d+@)", v)
            if m_dur:
                token_found_dur = m_dur.group(1)
    if token_found_temp:
        out["temperature_token"] = token_found_temp
        out.pop("temperature_value", None); out.pop("temperature_unit", None)
    if token_found_dur:
        out["duration_token"] = token_found_dur
        out.pop("duration_value", None); out.pop("duration_unit", None)

    cleaned: Dict[str, Any] = {}
    for k, v in out.items():
        if k == "reagent" or k.startswith("reagent_") or k in SLOT_WHITELIST:
            if isinstance(v, (str,int,float,bool)) or v is None:
                cleaned[k] = v
            else:
                cleaned[k] = str(v)
    return cleaned

# ---------------- JSON-mode Prompt builders ----------------

def prompt_ordering(r: Dict[str, Any], ordering_key: str) -> str:
    steps = r.get("steps_to_order") or []
    ls = [f'- id="{s.get("step_id","")}": {s.get("description","")}' for s in steps]
    legend = r.get("legend", {})
    return f"""Context:
{r.get('context','')}

Question: Arrange the operations in the correct experimental order.
Return JSON ONLY with EXACT keys:
{{"{ordering_key}": ["<id1>","<id2>","<id3>", ...]}}

Steps:
{chr(10).join(ls)}

Legend (placeholders):
{json.dumps(legend, ensure_ascii=False)}"""

def prompt_contrastive(r: Dict[str, Any]) -> str:
    opts = r.get("options") or []
    legend = r.get("legend", {})
    return f"""Context:
{r.get('context','')}

Question: {r.get('question','')}

Options (choose ONE; answer must be exactly one of these strings):
{json.dumps(opts, ensure_ascii=False)}

Legend (placeholders):
{json.dumps(legend, ensure_ascii=False)}

Return JSON ONLY with EXACT keys:
{{"predicted_choice": "<one of options>",
  "predicted_option_idx": <int zero-based index>,
  "probs": [<p1>, <p2>, ...]
}}"""

def prompt_binary(r: Dict[str, Any], task_name: str) -> str:
    legend = r.get("legend", {})
    return f"""Context:
{r.get('context','')}

Question: {r.get('question','')}

Legend (placeholders):
{json.dumps(legend, ensure_ascii=False)}

Return JSON ONLY with EXACT keys:
{{"score": <number between 0 and 1>}}"""

def prompt_step_completion(r: Dict[str, Any]) -> str:
    legend = r.get("legend", {})
    q = r.get("question") or {}
    before = q.get("before","")
    after  = q.get("after","")
    before_action = q.get("before_action","")
    after_action  = q.get("after_action","")
    allowed = ", ".join(sorted(ALLOWED_ACTIONS))
    return f"""A reaction step is missing between two fragments. Fill it with ONE action from this set and minimal slots.
Allowed actions: {allowed}

CRITICAL RULES:
- Use ONLY placeholder ids for chemicals as given in Legend (e.g., "$1$", "$5$"). NEVER reveal names.
- If a quantity exists, split into "amount_value" (number) and "amount_unit" (string). Do NOT write "10 mL water".
- Tokens (e.g., "#6#", "@10@") are allowed for temperature/duration if present in Legend.
- Keep slots minimal and structured.

Before action: {before_action}
Before text:
{before}

After action: {after_action}
After text:
{after}

Legend (placeholders):
{json.dumps(legend, ensure_ascii=False)}

Return JSON ONLY with EXACT keys:
{{"action":"<one_of_allowed_actions>",
  "slots":{{"<slot>":"<value>", ...}}
}}"""

def prompt_rationalization(r: Dict[str, Any]) -> str:
    legend = r.get("legend", {})
    return f"""Context:
{r.get('context','')}

Question: {r.get('question','')}

Legend (placeholders):
{json.dumps(legend, ensure_ascii=False)}

Return JSON ONLY with EXACT keys:
{{"gold_rationale":"<1-3 sentences in English only>"}}"""

# ---------------- JSON-mode Post-processors ----------------
def _canonicalize_step_token(tok: str) -> str:
    tok = tok.strip()
    # Already valid as-is.
    if tok.isdigit():
        return tok

    # Match id0 / id1 / id23
    m = re.fullmatch(r"id(\d+)", tok)
    if m:
        return m.group(1)

    # Broader fallback: extract the first digit sequence, e.g. "step_2" -> "2".
    m = re.search(r"\d+", tok)
    if m:
        return m.group(0)

    return tok

def post_ordering(obj: Dict[str, Any], r: Dict[str, Any], ordering_key: str) -> Dict[str, Any]:
    steps = r.get("steps_to_order") or []
    expected = [str(s.get("step_id", "")) for s in steps]
    got = obj.get(ordering_key) or obj.get("order") or obj.get("predicted_order") or []

    # Try to recover model intent from either JSON or raw text.
    if not isinstance(got, list) or not all(isinstance(x, (str, int)) for x in got):
        raw = obj.get("_raw", "") or ""
        ids = re.findall(r'["\']?([A-Za-z0-9_\-]+)["\']?', raw)
        got = [str(x) for x in ids] if ids else []

    seen = set()
    clean: List[str] = []
    for x in map(str, got):
        y = _canonicalize_step_token(str(x))
        if y in expected and y not in seen:
            clean.append(y)
            seen.add(y)

    # Critical behavior: if no valid id is matched, return an empty list instead
    # of fabricating an answer from the expected order.
    if not clean:
        return {ordering_key: []}

    # Only fill in remaining ids after at least some valid ids were matched.
    for eid in expected:
        if eid not in seen:
            clean.append(eid)

    return {ordering_key: clean}

def post_contrastive(obj: Dict[str, Any], r: Dict[str, Any], probs_mode: str = "onehot") -> Dict[str, Any]:
    opts = r.get("options") or []
    choice = obj.get("predicted_choice") or obj.get("choice")
    pred_idx = obj.get("predicted_option_idx", obj.get("pred_idx"))

    # Try to recover the choice from _raw text.
    if choice not in opts:
        raw = obj.get("_raw", "") or ""
        for o in opts:
            if isinstance(o, str) and o in raw:
                choice = o
                break

    # Critical behavior: do not force a fallback to opts[0] as the default option.
    if not isinstance(pred_idx, int) or not (0 <= pred_idx < len(opts)):
        pred_idx = opts.index(choice) if choice in opts else -1

    probs = obj.get("probs")
    if isinstance(probs, list) and len(probs) == len(opts):
        fixed: List[float] = []
        for p in probs:
            try:
                v = float(p)
                if v != v:  # NaN
                    v = 0.0
                if v < 0:
                    v = 0.0
                fixed.append(v)
            except Exception:
                fixed.append(0.0)
        s = sum(fixed)
        if s <= 0 and len(opts) > 0:
            # Only build a one-hot vector when pred_idx is valid, avoiding a fabricated 0th option.
            if 0 <= pred_idx < len(opts):
                probs = [0.0] * len(opts)
                probs[pred_idx] = 1.0
            else:
                probs = [0.0] * len(opts)
        elif s > 0:
            probs = [v / s for v in fixed]
        else:
            probs = []
    else:
        if probs_mode == "uniform" and len(opts) > 0:
            probs = [1.0 / len(opts)] * len(opts)
        else:
            probs = [0.0] * len(opts)
            if 0 <= pred_idx < len(opts):
                probs[pred_idx] = 1.0

    return {
        "predicted_choice": choice if choice in opts else "",
        "predicted_option_idx": int(pred_idx) if isinstance(pred_idx, int) else -1,
        "probs": probs,
    }

def post_binary(obj: Dict[str, Any], emit_legacy: bool, threshold: float = 0.5) -> Dict[str, Any]:
    """
    Post-process binary prediction.

    - Normally obj should be a JSON dict containing "score" or "prob_positive".
    - If obj is malformed (for example, the model returned "YES"/"NO" text instead
      of JSON), treat it as a parse failure and use a conservative fallback:
      score=0.5, label=False.
    """
    # If the model did not return JSON as required and instead returned a string
    # or another type, use the conservative fallback directly.
    if not isinstance(obj, dict):
        score = 0.5
        label = False
        out = {"score": score, "label": label}
        if emit_legacy:
            out["predicted_label"] = label
            out["prob_positive"] = score
        return out

    # Normal path: read score / prob_positive from JSON.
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


def post_step_completion(obj: Dict[str, Any], r: Dict[str, Any]) -> Dict[str, Any]:
    action = str(obj.get("action", "")).strip().upper()
    # If the predicted action is outside the allowed set, keep it empty so
    # evaluation can mark it as invalid/unrecognized instead of forcing STIR.
    if action not in ALLOWED_ACTIONS:
        action = ""
    slots = canonicalize_slots(obj.get("slots") or {}, legend=r.get("legend") or {})
    return {"action": action, "slots": slots}

def post_rationalization(obj: Any) -> Dict[str, Any]:
    if isinstance(obj, str):
        return {"gold_rationale": obj.strip()}
    if not isinstance(obj, dict):
        return {"gold_rationale": ""}

    rat = (
        obj.get("gold_rationale")
        or obj.get("rationale")
        or obj.get("predicted_rationale")
        or obj.get("_raw", "")
    )

    # Handle list and other non-string types.
    if isinstance(rat, list):
        rat = " ".join(str(x) for x in rat)
    elif not isinstance(rat, str):
        rat = str(rat)

    rat = (rat or "").strip()
    return {"gold_rationale": rat}

_CODEBLOCK_RE = re.compile(r"```(?:json|JSON)?\s*([\s\S]*?)```", re.MULTILINE)
_TAG_RE = re.compile(r"</?answer\s*>", re.IGNORECASE)

def normalize_rationale_text(s: str, max_chars: int = 1200) -> str:
    """
    Normalize rationale text to reduce formatting noise across different inference scripts.

    - Strip <answer> tags
    - If inside ```...``` code block, prefer the inner content
    - Remove surrounding quotes if the whole string is quoted
    - Collapse whitespace
    - Truncate to max_chars (optional) to reduce extreme-length artifacts
    """
    if not isinstance(s, str):
        return ""

    t = s.strip()

    # Prefer content inside a fenced code block if present (common in JSON-mode outputs)
    m = _CODEBLOCK_RE.search(t)
    if m:
        t = m.group(1).strip()

    # Remove <answer> wrappers if present
    t = _TAG_RE.sub("", t).strip()

    # If it's a JSON object, try to parse and extract a key (defensive)
    if t.startswith("{") and t.endswith("}"):
        try:
            obj = json.loads(t)
            if isinstance(obj, dict):
                for k in ("gold_rationale", "rationale", "predicted_rationale", "answer"):
                    if isinstance(obj.get(k), str) and obj[k].strip():
                        t = obj[k].strip()
                        break
        except Exception:
            pass

    # Remove wrapping quotes if the whole thing is quoted
    if (t.startswith('"') and t.endswith('"')) or (t.startswith("'") and t.endswith("'")):
        t = t[1:-1].strip()

    # Collapse whitespace
    t = re.sub(r"\s+", " ", t).strip()

    # Optional truncation (keeps comparisons stable if some outputs are very long)
    if max_chars and len(t) > max_chars:
        t = t[:max_chars].rstrip()

    return t

# ---------------- Validation ----------------

def validate_prediction(ttype: str, pred: Dict[str, Any], ordering_key: str) -> None:
    if ttype == "ordering":
        assert ordering_key in pred and isinstance(pred[ordering_key], list)
    elif ttype == "contrastive_choice":
        assert "predicted_option_idx" in pred and isinstance(pred["predicted_option_idx"], int)
        assert "probs" in pred and isinstance(pred["probs"], list)
    elif ttype in ("step_validation","condition_validation"):
        assert "score" in pred and "label" in pred
    elif ttype == "step_completion":
        assert "action" in pred and "slots" in pred
    elif ttype == "rationalization":
        assert "gold_rationale" in pred and isinstance(pred["gold_rationale"], str)


# ---------------- SFT-style prompt & parsing ----------------

_ANSWER_BLOCK_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.IGNORECASE | re.DOTALL)
_JSON_OBJ_RE = re.compile(r"\{[\s\S]*\}")

def build_sft_prompt(r: Dict[str, Any]) -> Optional[str]:
    if build_ordering_prompt is None:
        return None

    ttype = r.get("task_type")
    try:
        if ttype == "ordering":
            return build_ordering_prompt(r)
        if ttype == "contrastive_choice":
            return build_contrastive_choice_prompt(r)
        if ttype == "step_validation":
            return build_validation_prompt(
                r,
                "Validate whether the described step is scientifically appropriate given the context.",
            )
        if ttype == "condition_validation":
            return build_validation_prompt(
                r,
                "Evaluate if the experimental conditions (temperature, time, stoichiometry, etc.) are reasonable.",
            )
        if ttype == "step_completion":
            return build_step_completion_prompt(r)
        if ttype == "rationalization":
            return build_rationalization_prompt(r)
        return None
    except Exception as e:
        print(f"[warn] build_sft_prompt failed for task_id={r.get('task_id')}: {e}")
        return None

def _extract_answer_block(text: str) -> str:
    if not isinstance(text, str):
        return ""
    m = _ANSWER_BLOCK_RE.search(text)
    if m:
        return m.group(1).strip()
    return text.strip()

def _parse_sft_ordering(r: Dict[str, Any], ans: str, ordering_key: str) -> Dict[str, Any]:
    """
    SFT ordering parsing logic. It no longer calls post_ordering, but it stays
    aligned with the JSON path:
    - Use the same expected step_id list from steps_to_order.
    - Extract candidate tokens from the SFT <answer> text with regex.
    - Run each token through _canonicalize_step_token (supports id0 / step_2 etc.).
    - Collect matched valid ids in first-appearance order with deduplication.
    - If no valid id is matched, return an empty list.
    - If some ids are matched, append remaining ids in expected order.
    """
    steps = r.get("steps_to_order") or []
    expected = [str(s.get("step_id", "")) for s in steps]

    # Extract candidate tokens from ans, staying close to the JSON-path regex behavior.
    tokens = re.findall(r"[A-Za-z0-9_\-]+", ans or "")

    seen = set()
    seq: List[str] = []

    # 1) Process each token with _canonicalize_step_token, matching the JSON-path leniency.
    for tok in tokens:
        y = _canonicalize_step_token(str(tok))
        if y in expected and y not in seen:
            seq.append(y)
            seen.add(y)

    # Key behavior: if no valid id is matched at all, return an empty list
    # instead of fabricating an answer from the expected order.
    if not seq:
        return {ordering_key: []}

    # 2) Only append remaining step_ids after some valid prediction already exists.
    for eid in expected:
        if eid not in seen:
            seq.append(eid)

    return {ordering_key: seq}

def _parse_sft_contrastive(r: Dict[str, Any], ans: str, probs_mode: str) -> Dict[str, Any]:
    # NOTE: in probs_mode="lm", we will override in run() (logits scoring),
    # so this parser can stay as a simple fallback.
    opts = r.get("options") or []
    n = len(opts)
    idx = -1  # Default to "no valid index".

    m = re.search(r"-?\d+", ans)
    if m:
        try:
            idx = int(m.group(0))
        except Exception:
            idx = -1

    # If the parsed idx is out of range, mark it invalid instead of forcing 0.
    if not (0 <= idx < n):
        idx = -1

    choice = opts[idx] if (0 <= idx < n) else ""

    if n > 0:
        if probs_mode == "uniform":
            probs = [1.0 / n] * n
        else:
            probs = [0.0] * n
            if 0 <= idx < n:
                probs[idx] = 1.0
    else:
        probs = []

    return {
        "predicted_choice": choice,
        "predicted_option_idx": idx,
        "probs": probs,
    }


def _parse_sft_binary(ans: str, emit_legacy: bool, threshold: float) -> Dict[str, Any]:
    """
    SFT binary parsing aligned with the JSON path:
    - Always output the neutral probability score=0.5 rather than inventing confidence.
    - YES / NO decides the direction.
    - If the answer is fully ambiguous, derive label using post_binary logic:
      bool(score >= threshold).
    """
    s = (ans or "").strip()
    up = s.upper()

    label: Optional[bool] = None

    # 1) First inspect the leading token (Y... / N...).
    parts = s.split()
    if parts:
        token = parts[0].strip().upper()
        if token.startswith("Y"):
            label = True
        elif token.startswith("N"):
            label = False

    # 2) Then run a full-text heuristic pass.
    if label is None:
        if "YES" in up and "NO" not in up:
            label = True
        elif "NO" in up and "YES" not in up:
            label = False
        else:
            # Keep label=None here and let the later score/threshold fallback decide,
            # matching post_binary default behavior.
            label = None

    # 3) Probability: use a neutral 0.5 throughout the SFT path.
    score = 0.5

    # 4) Label output:
    #    - If YES/NO can be determined, use that label.
    #    - Otherwise use the JSON-path rule: bool(score >= threshold).
    if label is None:
        label_out = bool(score >= threshold)
    else:
        label_out = bool(label)

    out = {"score": score, "label": label_out}
    if emit_legacy:
        out["predicted_label"] = label_out
        out["prob_positive"] = score
    return out

_JSON_CODEBLOCK_RE = re.compile(
    r"```(?:json)?\s*(\{.*?\})\s*```",
    re.DOTALL | re.IGNORECASE,
)

def _extract_json_from_answer(answer: str) -> dict:
    """
    Extract a JSON object from model output as robustly as possible:
    - Support ```json ... ``` code blocks (common for Gemma/Mistral/Qwen).
    - Support extra explanatory text before or after the first {...}.
    - Return {"_raw": answer} when parsing fails.
    """
    if not isinstance(answer, str):
        return {"_raw": answer}

    text = answer.strip()

    # 1) First try to capture a ```json ... ``` code block.
    m = _JSON_CODEBLOCK_RE.search(text)
    if m:
        candidate = m.group(1).strip()
    else:
        # 2) Otherwise find the first { ... } fragment.
        first = text.find("{")
        last = text.rfind("}")
        if first != -1 and last != -1 and last > first:
            candidate = text[first:last + 1].strip()
        else:
            return {"_raw": answer}

    # 3) Try json.loads.
    try:
        obj = json.loads(candidate)
        if isinstance(obj, dict):
            return obj
        # Some models return a list; if so, fall back to _raw instead of forcing dict logic.
        return {"_raw": answer}
    except Exception:
        return {"_raw": answer}

def _parse_sft_step_completion(r: Dict[str, Any], ans: str) -> Dict[str, Any]:
    raw_obj = _extract_json_from_answer(ans)
    if not isinstance(raw_obj, dict):
        raw_obj = {}
    return post_step_completion(raw_obj, r)

def _parse_sft_rationalization(ans: str) -> Dict[str, Any]:
    return {"gold_rationale": normalize_rationale_text(ans)}

def parse_sft_output(
    r: Dict[str, Any],
    raw_output: str,
    ordering_key: str,
    probs_mode: str,
    emit_legacy_binary: bool,
    binary_threshold: float,
) -> Dict[str, Any]:
    ttype = r.get("task_type")
    ans = _extract_answer_block(raw_output)

    if ttype == "ordering":
        return _parse_sft_ordering(r, ans, ordering_key)
    if ttype == "contrastive_choice":
        return _parse_sft_contrastive(r, ans, probs_mode)
    if ttype in ("step_validation", "condition_validation"):
        return _parse_sft_binary(ans, emit_legacy_binary, binary_threshold)
    if ttype == "step_completion":
        return _parse_sft_step_completion(r, ans)
    if ttype == "rationalization":
        return _parse_sft_rationalization(ans)
    return {}

# ---------------- JSON-mode prompt dispatcher ----------------

def build_prompt(r: Dict[str, Any], ordering_key: str, probs_mode: str,
                 emit_legacy_binary: bool, binary_threshold: float):
    ttype = r.get("task_type")
    if ttype == "ordering":
        return prompt_ordering(r, ordering_key)
    if ttype == "contrastive_choice":
        return prompt_contrastive(r)
    if ttype in ("step_validation","condition_validation"):
        return prompt_binary(r, ttype)
    if ttype == "step_completion":
        return prompt_step_completion(r)
    if ttype == "rationalization":
        return prompt_rationalization(r)
    return None

def post_process(ttype: str, obj: Dict[str, Any], r: Dict[str, Any],
                 ordering_key: str, probs_mode: str,
                 emit_legacy_binary: bool, binary_threshold: float):
    if ttype == "ordering":
        return post_ordering(obj, r, ordering_key)
    if ttype == "contrastive_choice":
        return post_contrastive(obj, r, probs_mode=probs_mode)
    if ttype in ("step_validation","condition_validation"):
        return post_binary(obj, emit_legacy=emit_legacy_binary, threshold=binary_threshold)
    if ttype == "step_completion":
        return post_step_completion(obj, r)
    if ttype == "rationalization":
        return post_rationalization(obj)
    return {}

# ---------------- Main runner ----------------

def run(args):
    tokenizer, model = load_lora_model_and_tokenizer(
        base_model=args.base_model,
        adapter=args.adapter,
        device=args.device,
        dtype=args.dtype,
    )

    if args.prompt_style == "sft" and build_ordering_prompt is None:
        raise RuntimeError(
            "prompt_style='sft' requires chemreason.sft_unified prompt builders; "
            "please run from the repository root or add this package to PYTHONPATH."
        )

    outdir = os.path.dirname(args.out)
    if outdir:
        os.makedirs(outdir, exist_ok=True)

    n_written = 0
    with open(args.out, "w", encoding="utf-8") as fout:
        for r in read_jsonl(args.prompts):
            tid = r.get("task_id")
            ttype = r.get("task_type")
            if not tid or not ttype:
                continue

            # ---- Binary lm mode: step_validation / condition_validation ----
            if ttype in ("step_validation", "condition_validation") and args.binary_mode == "lm":
            # if ttype in ("condition_validation") and args.binary_mode == "lm":
                lm_up = prompt_binary_yesno_only(r, ttype)

                # Keep prompt_ids construction fixed to system+user chat format for better vLLM parity.
                lm_text = _build_chat_text_json_mode(tokenizer, SYSTEM_PROMPT, lm_up)
                prompt_ids = tokenizer(lm_text, return_tensors="pt")["input_ids"]

                score = _lm_binary_prob_yes_from_prompt_ids(
                    model=model,
                    tokenizer=tokenizer,
                    prompt_ids=prompt_ids,
                    device=model.device,
                    eps=args.lm_binary_eps,
                )

                pred = post_binary({"score": score}, emit_legacy=args.emit_legacy_binary, threshold=args.binary_threshold)

                record = {"task_id": tid, "task_type": ttype, "prediction": pred}
                fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                fout.flush()
                n_written += 1
                if n_written % 100 == 0:
                    print(f"[progress] wrote {n_written} predictions...", flush=True)
                continue

            # ---------------- LM mode for contrastive_choice (skip generation) ----------------
            if ttype == "contrastive_choice" and args.probs_mode == "lm":
                opts = r.get("options") or []
                K = len(opts)
                if K <= 0:
                    pred = {"predicted_choice": "", "predicted_option_idx": 0, "probs": []}
                else:
                    lm_up = prompt_contrastive_index_only(r)
                    lm_text = _build_chat_text_json_mode(tokenizer, SYSTEM_PROMPT, lm_up)  # Fixed system+user layout.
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

                record = {"task_id": tid, "task_type": ttype, "prediction": pred}
                fout.write(json.dumps(record, ensure_ascii=False))
                fout.write("\n")
                fout.flush()
                n_written += 1
                if n_written % 100 == 0:
                    print(f"[progress] wrote {n_written} predictions...", flush=True)
                continue

            # ---------------- Default paths (all other tasks) ----------------
            if args.prompt_style == "json":
                up = build_prompt(
                    r, args.ordering_key, args.probs_mode,
                    args.emit_legacy_binary, args.binary_threshold
                )
                if up is None:
                    continue

                if args.max_new_tokens > 0:
                    max_tok = args.max_new_tokens
                else:
                    max_tok = 200 if ttype in ("step_completion","rationalization") else (
                        128 if ttype == "ordering" else 96
                    )

                obj, raw = chat_json_hf(
                    tokenizer, model,
                    SYSTEM_PROMPT, up,
                    max_tokens=max_tok,
                    temperature=args.temperature,
                )
                pred = post_process(
                    ttype, obj, r, args.ordering_key,
                    args.probs_mode, args.emit_legacy_binary, args.binary_threshold
                )

            else:
                up = build_sft_prompt(r)
                if not up:
                    continue

                if args.max_new_tokens > 0:
                    max_tok = args.max_new_tokens
                else:
                    max_tok = 200 if ttype in ("step_completion","rationalization") else (
                        128 if ttype == "ordering" else 96
                    )

                raw = chat_plain_hf(
                    tokenizer, model,
                    user_prompt=up,
                    max_tokens=max_tok,
                    temperature=args.temperature,
                )
                pred = parse_sft_output(
                    r,
                    raw_output=raw,
                    ordering_key=args.ordering_key,
                    probs_mode=args.probs_mode,
                    emit_legacy_binary=args.emit_legacy_binary,
                    binary_threshold=args.binary_threshold,
                )

                if ttype == "step_validation" or ttype == "condition_validation":
                    debug_write_raw(
                        args.out + ".debug_binary.jsonl",
                        {
                            "task_id": tid,
                            "task_type": ttype,
                            "prompt_style": "sft",
                            # The SFT path usually has no separate system prompt, but SYSTEM_PROMPT can be used if needed.
                            "system_prompt": "",
                            "user_prompt": up,   # Full prompt constructed for SFT.
                            "raw": raw,          # Raw generated text returned by chat_plain_hf.
                            "prediction": pred,  # Structured prediction after parse_sft_output.
                        },
                    )

            # schema check + fallback
            try:
                validate_prediction(ttype, pred, args.ordering_key)
            except Exception:
                if ttype == "ordering":
                    # On hard failure, emit an empty list to signal invalid prediction,
                    # rather than implicitly leaking a potentially correct order.
                    pred = {args.ordering_key: []}
                elif ttype == "contrastive_choice":
                    opts = r.get("options") or []
                    n = len(opts)
                    # On hard failure, treat as an uninformed guess: keep a valid index
                    # but use a uniform probability distribution over options.
                    probs = ([1.0 / n] * n) if n > 0 else []
                    pred = {
                        "predicted_choice": (opts[0] if n else ""),
                        "predicted_option_idx": 0 if n > 0 else 0,
                        "probs": probs,
                    }
                elif ttype in ("step_validation", "condition_validation"):
                    # On hard failure, emit a neutral score and mark as incorrect
                    # so models do not get free credit from parsing failures.
                    score = 0.5
                    label = False
                    pred = {"score": score, "label": label}
                    if args.emit_legacy_binary:
                        pred["predicted_label"] = label
                        pred["prob_positive"] = score
                elif ttype == "step_completion":
                    # Do NOT inject a fake chemical action like STIR; leave action empty.
                    pred = {"action": "", "slots": {}}
                elif ttype == "rationalization":
                    pred = {"gold_rationale": ""}


            record = {"task_id": tid, "task_type": ttype, "prediction": pred}
            fout.write(json.dumps(record, ensure_ascii=False))
            fout.write("\n")
            fout.flush()

            n_written += 1
            if n_written % 100 == 0:
                print(f"[progress] wrote {n_written} predictions...", flush=True)

    print(f"Wrote {n_written} predictions to {args.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True, help="path to prompts.jsonl")
    ap.add_argument("--out", default="predictions.jsonl", help="path to output predictions.jsonl")

    ap.add_argument("--base_model", required=True,
                    help="HF base model name or path, e.g. /path/to/Qwen2.5-7B-Instruct")
    ap.add_argument("--adapter", default=None,
                    help="LoRA adapter dir. If omitted, use base_model only.")
    ap.add_argument("--device", default="cuda", choices=["cuda","cpu"],
                    help="Device for inference.")
    ap.add_argument("--dtype", default="bf16", choices=["bf16","fp16","fp32"],
                    help="Compute dtype for model.")
    ap.add_argument("--temperature", type=float, default=0.0,
                    help="Sampling temperature (0 = greedy).")
    ap.add_argument("--max_new_tokens", type=int, default=0,
                    help="Override default max_new_tokens; 0 means per-task default.")

    ap.add_argument("--ordering_key", choices=["predicted_order","order"], default="predicted_order",
                    help="Key to emit for ordering predictions to match evaluator.")

    # UPDATED: add lm
    ap.add_argument("--probs_mode", choices=["onehot","uniform","lm"], default="onehot",
                    help=(
                        "For contrastive_choice probs. "
                        "'onehot'/'uniform' are heuristic. "
                        "'lm' computes probs from model logits under an index-only prompt (recommended for comparable log_loss)."
                    ))

    # NEW: lm knobs
    ap.add_argument("--lm_eps", type=float, default=1e-12,
                    help="Small epsilon added to lm probs before renormalization (stability).")

    ap.add_argument("--emit_legacy_binary", action="store_true",
                    help="Also emit predicted_label/prob_positive fields mirroring score/label.")
    ap.add_argument("--binary_threshold", type=float, default=0.5,
                    help="Threshold to convert score -> label (and predicted_label).")

    ap.add_argument(
        "--prompt_style",
        choices=["json", "sft"],
        default="json",
        help=(
            "json: JSON-only prompting (SYSTEM + Return JSON ONLY). "
            "sft: SFT-aligned prompt using chemreason.sft_unified per-task builders, parse <answer> back to prediction JSON."
        ),
    )

    ap.add_argument(
        "--binary_mode",
        choices=["gen", "lm"],
        default="gen",
        help="For step_validation/condition_validation: 'gen' parses generated output; 'lm' computes P(YES) from logits (recommended for comparable Brier/ECE/AUROC/AUPRC)."
    )
    ap.add_argument("--lm_binary_eps", type=float, default=1e-12,
                    help="epsilon prior when YES/NO token mass is missing (lm mode).")


    args = ap.parse_args()
    run(args)
