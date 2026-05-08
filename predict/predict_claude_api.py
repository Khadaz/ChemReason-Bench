#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
ChemReason-Bench: Unified Prediction Script (Claude API version)

Based on the OpenAI-compatible v2.6 script, adapted for Anthropic Claude API.

Key differences from OpenAI version:
- Uses anthropic Python SDK instead of openai
- Claude API does NOT support logprobs, so probs_mode="lm" and binary_mode="lm" are NOT available
- System prompt is passed as a separate parameter, not as a message
- Model names: claude-sonnet-4-20250514, claude-opus-4-20250514, etc.

Usage:
    python predict_api_claude.py \
        --prompts prompts.jsonl \
        --out predictions.jsonl \
        --base_model claude-sonnet-4-20250514 \
        --api_key YOUR_ANTHROPIC_API_KEY
"""

import os
import re
import json
import argparse
from typing import Any, Dict, Iterable, List, Tuple, Optional

# -------- Anthropic API backend --------
try:
    from anthropic import Anthropic
except ImportError:
    Anthropic = None  # type: ignore


def _require_anthropic():
    if Anthropic is None:
        raise RuntimeError(
            "anthropic python package is required for Claude API inference. "
            "Please `pip install anthropic` in your environment."
        )


def build_client(base_url: Optional[str], api_key: Optional[str]) -> Anthropic:
    """
    Build Anthropic client.

    - api_key: CLI --api_key or env ANTHROPIC_API_KEY
    - base_url: Optional custom endpoint (for proxies)
    """
    key = None
    if api_key and str(api_key).strip():
        key = str(api_key).strip()
    else:
        key = os.getenv("ANTHROPIC_API_KEY", "").strip() or None

    if not key:
        print(
            "Warning: No API Key provided. "
            "Please set ANTHROPIC_API_KEY or pass --api_key explicitly."
        )

    kwargs: Dict[str, Any] = {}
    if key:
        kwargs["api_key"] = key
    if base_url:
        kwargs["base_url"] = base_url.rstrip("/")

    return Anthropic(**kwargs)


def _api_create_message(
    client: Anthropic,
    model_name: str,
    sys_prompt: str,
    user_prompt: str,
    max_tokens: int,
    temperature: float,
):
    """
    Create a message using Claude API.
    
    Note: Claude API uses 'system' as a separate parameter, not as a message.
    """
    messages = [{"role": "user", "content": user_prompt}]
    
    kwargs = dict(
        model=model_name,
        max_tokens=int(max_tokens),
        messages=messages,
    )
    
    # Add system prompt if provided
    if sys_prompt and sys_prompt.strip():
        kwargs["system"] = sys_prompt
    
    # Claude API temperature must be between 0 and 1
    # Default to 0 for deterministic output, but allow up to 1
    temp = float(temperature)
    if temp < 0:
        temp = 0.0
    elif temp > 1:
        temp = 1.0
    kwargs["temperature"] = temp
    
    return client.messages.create(**kwargs)


def _api_extract_text(resp) -> str:
    """Extract text content from Claude API response."""
    try:
        # Claude API returns content as a list of content blocks
        content = resp.content
        if not content:
            return ""
        
        # Collect all text blocks
        texts = []
        for block in content:
            if hasattr(block, 'text'):
                texts.append(block.text)
            elif isinstance(block, dict) and block.get('type') == 'text':
                texts.append(block.get('text', ''))
        
        return "\n".join(texts).strip()
    except Exception:
        return ""


def chat_json_api(
    client: Anthropic,
    model_name: str,
    sys_prompt: str,
    user_prompt: str,
    max_tokens: int,
    temperature: float = 0.0,
) -> Tuple[Dict[str, Any], str]:
    """Make a chat completion and extract JSON from response."""
    resp = _api_create_message(
        client=client,
        model_name=model_name,
        sys_prompt=sys_prompt,
        user_prompt=user_prompt,
        max_tokens=max_tokens,
        temperature=temperature,
    )
    raw = _api_extract_text(resp)
    obj = _extract_json_from_answer(raw)
    return obj, raw


def chat_plain_api(
    client: Anthropic,
    model_name: str,
    user_prompt: str,
    max_tokens: int,
    temperature: float = 0.0,
) -> str:
    """Plain completion with a single user message."""
    resp = client.messages.create(
        model=model_name,
        max_tokens=int(max_tokens),
        messages=[{"role": "user", "content": user_prompt}],
        temperature=float(min(max(temperature, 0), 1)),
    )
    return _api_extract_text(resp)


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
    "ADD", "WASH", "FILTER", "EXTRACT", "REFLUX", "QUENCH", "RECRYSTALLIZE",
    "PARTITION", "TRITURATE", "YIELD", "PH", "STIR", "CONCENTRATE", "MAKESOLUTION",
    "DRYSOLUTION", "COLLECTLAYER", "SETTEMPERATURE", "WAIT", "PHASESEPARATION",
    "DRYSOLID", "DEGAS", "MICROWAVE", "SONICATE", "COLUMN", "DISTILL", "EVAPORATE", "TRANSFER"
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
    """Kept for compatibility."""
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False))
            f.write("\n")


# ---------------- Unit normalization (minimal UCUM) ----------------

DEFAULT_UCUM = {
    # volume
    "μl": "uL", "µl": "uL", "ul": "uL", "μL": "uL", "µL": "uL", "ul.": "uL", "uL": "uL",
    "ml": "mL", "mL": "mL", "l": "L", "L": "L", "liter": "L", "litre": "L", "ltrs": "L",
    # mass
    "mg": "mg", "g": "g", "kg": "kg", "µg": "ug", "μg": "ug", "ug": "ug", "ng": "ng",
    # amount
    "mol": "mol", "mmol": "mmol", "µmol": "umol", "μmol": "umol", "umol": "umol",
    "mole": "mol", "moles": "mol",
    # time
    "s": "s", "sec": "s", "secs": "s", "second": "s", "seconds": "s",
    "min": "min", "mins": "min", "minute": "min", "minutes": "min",
    "h": "h", "hr": "h", "hour": "h", "hours": "h",
    # temperature
    "°c": "C", "c": "C", "°f": "F", "f": "F", "k": "K", "C": "C", "F": "F", "K": "K",
    # concentration
    "m": "M", "M": "M", "n": "N", "N": "N",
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


def to_placeholder(val: Any, name2id: Dict[str, str]) -> Any:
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
    "reactant", "substrate", "nucleophile", "base", "acid", "solvent", "reagent",
    "chemical", "chemical_id", "with_chemical", "wash_with",
    "drying_agent", "solid_dry_with", "dry_agent", "dry_with",
}

SLOT_WHITELIST = {
    "reagent",
    "amount_value", "amount_unit",
    "duration_value", "duration_unit",
    "temperature_value", "temperature_unit",
    "duration_token", "temperature_token",
}

TIME_UNITS = {"s", "min", "h"}
TEMP_UNITS = {"C", "F", "K"}


def _migrate_amount_to_duration(out: Dict[str, Any]) -> None:
    if out.get("amount_unit") in TIME_UNITS:
        out["duration_value"] = out.get("amount_value")
        out["duration_unit"] = out.get("amount_unit")
        out.pop("amount_value", None)
        out.pop("amount_unit", None)


def _sanitize_units(out: Dict[str, Any]) -> None:
    for k in ("amount_unit", "duration_unit", "temperature_unit"):
        if k in out and isinstance(out[k], str):
            out[k] = norm_unit(out[k])

    if "amount_unit" in out and out["amount_unit"] not in {"mg", "g", "kg", "ug", "ng", "uL", "mL", "L", "mol", "mmol", "umol"}:
        if out["amount_unit"] in TIME_UNITS:
            _migrate_amount_to_duration(out)
        elif out["amount_unit"] in TEMP_UNITS:
            out["temperature_value"] = out.get("amount_value")
            out["temperature_unit"] = out.get("amount_unit")
            out.pop("amount_value", None)
            out.pop("amount_unit", None)
        else:
            out.pop("amount_value", None)
            out.pop("amount_unit", None)


def canonicalize_slots(slots: Dict[str, Any], legend: Dict[str, str]) -> Dict[str, Any]:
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
        if low in {"amount", "volume", "mass", "quantity", "qty", "dose"} and isinstance(out[key], str):
            parsed = parse_amount_blob(out[key])
            if parsed:
                out["amount_value"], out["amount_unit"] = parsed
            out.pop(key, None)
        elif low in {"temperature", "temp"} and isinstance(out[key], str):
            parsed = parse_amount_blob(out[key])
            if parsed:
                out["temperature_value"], out["temperature_unit"] = parsed
            out.pop(key, None)
        elif low in {"time", "duration"} and isinstance(out[key], str):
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

    for num_key in ("amount_value", "duration_value", "temperature_value"):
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
        out.pop("temperature_value", None)
        out.pop("temperature_unit", None)
    if token_found_dur:
        out["duration_token"] = token_found_dur
        out.pop("duration_value", None)
        out.pop("duration_unit", None)

    cleaned: Dict[str, Any] = {}
    for k, v in out.items():
        if k == "reagent" or k.startswith("reagent_") or k in SLOT_WHITELIST:
            if isinstance(v, (str, int, float, bool)) or v is None:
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
    before = q.get("before", "")
    after = q.get("after", "")
    before_action = q.get("before_action", "")
    after_action = q.get("after_action", "")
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
    if tok.isdigit():
        return tok
    m = re.fullmatch(r"id(\d+)", tok)
    if m:
        return m.group(1)
    m = re.search(r"\d+", tok)
    if m:
        return m.group(0)
    return tok


def post_ordering(obj: Dict[str, Any], r: Dict[str, Any], ordering_key: str) -> Dict[str, Any]:
    steps = r.get("steps_to_order") or []
    expected = [str(s.get("step_id", "")) for s in steps]
    got = obj.get(ordering_key) or obj.get("order") or obj.get("predicted_order") or []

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

    if not clean:
        return {ordering_key: []}

    for eid in expected:
        if eid not in seen:
            clean.append(eid)

    return {ordering_key: clean}


def post_contrastive(obj: Dict[str, Any], r: Dict[str, Any], probs_mode: str = "onehot") -> Dict[str, Any]:
    opts = r.get("options") or []
    choice = obj.get("predicted_choice") or obj.get("choice")
    pred_idx = obj.get("predicted_option_idx", obj.get("pred_idx"))

    if choice not in opts:
        raw = obj.get("_raw", "") or ""
        for o in opts:
            if isinstance(o, str) and o in raw:
                choice = o
                break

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
    if action not in ALLOWED_ACTIONS:
        action = ""
    slots = canonicalize_slots(obj.get("slots") or {}, legend=r.get("legend") or {})
    return {"action": action, "slots": slots}


def post_rationalization(obj: Any) -> Dict[str, Any]:
    if isinstance(obj, str):
        return {"gold_rationale": obj.strip()}
    if not isinstance(obj, dict):
        return {"gold_rationale": ""}
    rat = obj.get("gold_rationale") or obj.get("rationale") or obj.get("predicted_rationale") or obj.get("_raw", "")
    rat = (rat or "").strip()
    return {"gold_rationale": rat}


_CODEBLOCK_RE = re.compile(r"```(?:json|JSON)?\s*([\s\S]*?)```", re.MULTILINE)
_TAG_RE = re.compile(r"</?answer\s*>", re.IGNORECASE)


def normalize_rationale_text(s: str, max_chars: int = 1200) -> str:
    if not isinstance(s, str):
        return ""

    t = s.strip()

    m = _CODEBLOCK_RE.search(t)
    if m:
        t = m.group(1).strip()

    t = _TAG_RE.sub("", t).strip()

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

    if (t.startswith('"') and t.endswith('"')) or (t.startswith("'") and t.endswith("'")):
        t = t[1:-1].strip()

    t = re.sub(r"\s+", " ", t).strip()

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
    elif ttype in ("step_validation", "condition_validation"):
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
    steps = r.get("steps_to_order") or []
    expected = [str(s.get("step_id", "")) for s in steps]

    tokens = re.findall(r"[A-Za-z0-9_\-]+", ans)
    seq: List[str] = []
    seen = set()

    for tok in tokens:
        if tok in expected and tok not in seen:
            seq.append(tok)
            seen.add(tok)

    for tok in tokens:
        if tok.isdigit():
            idx = int(tok)
            if 0 <= idx < len(expected):
                sid = expected[idx]
                if sid not in seen:
                    seq.append(sid)
                    seen.add(sid)

    if not seq:
        return {ordering_key: []}

    for eid in expected:
        if eid not in seen:
            seq.append(eid)

    return {ordering_key: seq}


def _parse_sft_contrastive(r: Dict[str, Any], ans: str, probs_mode: str) -> Dict[str, Any]:
    opts = r.get("options") or []
    n = len(opts)
    idx = -1

    m = re.search(r"-?\d+", ans)
    if m:
        try:
            idx = int(m.group(0))
        except Exception:
            idx = -1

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
    token = ""
    parts = ans.strip().split()
    if parts:
        token = parts[0].strip().upper()

    if token.startswith("Y"):
        label = True
    elif token.startswith("N"):
        label = False
    else:
        up = ans.upper()
        if "YES" in up and "NO" not in up:
            label = True
        elif "NO" in up and "YES" not in up:
            label = False
        else:
            label = False

    score = 0.5

    out = {"score": score, "label": bool(label)}
    if emit_legacy:
        out["predicted_label"] = out["label"]
        out["prob_positive"] = score
    return out


_JSON_CODEBLOCK_RE = re.compile(
    r"```(?:json)?\s*(\{.*?\})\s*```",
    re.DOTALL | re.IGNORECASE,
)


def _extract_json_from_answer(answer: str) -> dict:
    if not isinstance(answer, str):
        return {"_raw": answer}

    text = answer.strip()

    m = _JSON_CODEBLOCK_RE.search(text)
    if m:
        candidate = m.group(1).strip()
    else:
        first = text.find("{")
        last = text.rfind("}")
        if first != -1 and last != -1 and last > first:
            candidate = text[first:last + 1].strip()
        else:
            return {"_raw": answer}

    try:
        obj = json.loads(candidate)
        if isinstance(obj, dict):
            return obj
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
    if ttype in ("step_validation", "condition_validation"):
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
    if ttype in ("step_validation", "condition_validation"):
        return post_binary(obj, emit_legacy=emit_legacy_binary, threshold=binary_threshold)
    if ttype == "step_completion":
        return post_step_completion(obj, r)
    if ttype == "rationalization":
        return post_rationalization(obj)
    return {}

# ---------------- Main runner (Claude API backend) ----------------


def run(args):
    _require_anthropic()
    client = build_client(args.api_base, args.api_key)

    if args.prompt_style == "sft" and build_ordering_prompt is None:
        raise RuntimeError(
            "prompt_style='sft' requires chemreason.sft_unified prompt builders; "
            "please run from the repository root or add this package to PYTHONPATH."
        )

    # Claude API does NOT support logprobs
    if args.probs_mode == "lm":
        print(
            "Warning: probs_mode='lm' is NOT supported by Claude API (no logprobs). "
            "Falling back to probs_mode='gen' with uniform probs for unsupported cases."
        )
    if args.binary_mode == "lm":
        print(
            "Warning: binary_mode='lm' is NOT supported by Claude API (no logprobs). "
            "Falling back to binary_mode='gen'."
        )

    outdir = os.path.dirname(args.out)
    if outdir:
        os.makedirs(outdir, exist_ok=True)

    n_written = 0
    with open(args.out, "w", encoding="utf-8") as fout:
        for r in read_jsonl(args.prompts):
            tid = str(r.get("task_id", "")).strip()
            ttype = str(r.get("task_type", "")).strip()
            
            # Since Claude doesn't support logprobs, always use gen mode
            probs_mode_this = "gen" if args.probs_mode == "lm" else args.probs_mode

            if not tid or not ttype:
                continue

            # ---- Normal generation mode ----
            if args.prompt_style == "json":
                up = build_prompt(
                    r, args.ordering_key, probs_mode_this,
                    args.emit_legacy_binary, args.binary_threshold
                )
                if up is None:
                    continue

                if args.max_new_tokens > 0:
                    max_tok = args.max_new_tokens
                else:
                    max_tok = 200 if ttype in ("step_completion", "rationalization") else (
                        128 if ttype == "ordering" else 96
                    )

                try:
                    obj, raw = chat_json_api(
                        client=client,
                        model_name=args.base_model,
                        sys_prompt=SYSTEM_PROMPT,
                        user_prompt=up,
                        max_tokens=max_tok,
                        temperature=args.temperature,
                    )
                except Exception as e:
                    print(f"[error] API call failed for task_id={tid}: {e}")
                    continue

                pred = post_process(
                    ttype, obj, r, args.ordering_key,
                    probs_mode_this, args.emit_legacy_binary, args.binary_threshold
                )

            else:
                # prompt_style == "sft"
                up = build_sft_prompt(r)
                if up is None:
                    continue

                if args.max_new_tokens > 0:
                    max_tok = args.max_new_tokens
                else:
                    max_tok = 220 if ttype in ("step_completion", "rationalization") else 128

                try:
                    raw = chat_plain_api(
                        client=client,
                        model_name=args.base_model,
                        user_prompt=up,
                        max_tokens=max_tok,
                        temperature=args.temperature,
                    )
                except Exception as e:
                    print(f"[error] API call failed for task_id={tid}: {e}")
                    continue

                pred = parse_sft_output(
                    r,
                    raw_output=raw,
                    ordering_key=args.ordering_key,
                    probs_mode=probs_mode_this,
                    emit_legacy_binary=args.emit_legacy_binary,
                    binary_threshold=args.binary_threshold,
                )

            record = {"task_id": tid, "task_type": ttype, "prediction": pred}
            if args.save_raw:
                record["_raw"] = raw
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
            fout.flush()

            n_written += 1
            if n_written % 100 == 0:
                print(f"[progress] wrote {n_written} predictions...", flush=True)

    print(f"Wrote {n_written} predictions to {args.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="ChemReason-Bench prediction script using Claude API"
    )
    ap.add_argument("--prompts", required=True, help="path to prompts.jsonl")
    ap.add_argument("--out", default="predictions.jsonl", help="path to output predictions.jsonl")

    # API params
    ap.add_argument(
        "--api_base",
        default="",
        help=(
            "Optional Anthropic API base URL. "
            "Leave empty to use the official endpoint; "
            "set this if you are using a proxy."
        ),
    )
    ap.add_argument(
        "--api_key",
        default=None,
        help="Anthropic API key (or set env ANTHROPIC_API_KEY).",
    )
    ap.add_argument(
        "--base_model",
        required=True,
        help=(
            "Claude model name, e.g. claude-sonnet-4-20250514, "
            "claude-opus-4-20250514, claude-3-5-sonnet-20241022, etc."
        ),
    )

    # Generation params
    ap.add_argument("--save_raw", action="store_true", help="also save raw model output in predictions.jsonl")
    ap.add_argument("--temperature", type=float, default=0.0, help="generation temperature (0-1 for Claude)")
    ap.add_argument("--max_new_tokens", type=int, default=0, help="override default max tokens per task (0=auto)")
    ap.add_argument("--ordering_key", default="predicted_order", help="JSON key name for ordering predictions")

    ap.add_argument(
        "--prompt_style",
        choices=["json", "sft"],
        default="json",
        help="json: system+user (JSON-only); sft: use chemreason.sft_unified builders (plain text).",
    )

    # NOTE: These options are kept for CLI compatibility but have limited functionality with Claude
    ap.add_argument(
        "--probs_mode",
        choices=["gen", "lm"],
        default="gen",
        help=(
            "For contrastive_choice: gen=generate choice. "
            "NOTE: lm mode is NOT supported by Claude API (no logprobs), will fall back to gen."
        ),
    )
    ap.add_argument(
        "--lm_eps",
        type=float,
        default=1e-12,
        help="(Unused for Claude - kept for CLI compatibility)",
    )

    ap.add_argument(
        "--binary_mode",
        choices=["gen", "lm"],
        default="gen",
        help=(
            "For step_validation/condition_validation: gen=generate. "
            "NOTE: lm mode is NOT supported by Claude API, will fall back to gen."
        ),
    )
    ap.add_argument(
        "--lm_binary_eps",
        type=float,
        default=1e-12,
        help="(Unused for Claude - kept for CLI compatibility)",
    )

    ap.add_argument(
        "--top_logprobs",
        type=int,
        default=20,
        help="(Unused for Claude - kept for CLI compatibility)",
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
        help="Threshold to convert score -> label (and predicted_label).",
    )

    args = ap.parse_args()
    run(args)
