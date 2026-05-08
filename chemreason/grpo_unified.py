#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
grpo_unified.py

GRPO-style helpers for ChemReason-Bench.

- Input: a single raw benchmark record `rec` (of the kind found in `prompts.jsonl`).
- Output:
  1) A GRPO-training-style prompt string (`build_grpo_prompt` / `build_input_for_record`).
  2) Given the model's free-form generated text, parse it into a benchmark-aligned
     prediction structure (`parse_grpo_output`).

Design idea:
  GRPO mode = "benchmark sample => GRPO training-style prompt
             => model free generation => task-specific parser
             => benchmark unified schema".
"""

from __future__ import annotations

import json
import re
import uuid
from typing import Any, Dict, List, Optional, Callable


# --------------------- Action space for step_completion ---------------------


ALLOWED_ACTIONS = {
    "ADD", "WASH", "FILTER", "EXTRACT", "REFLUX", "QUENCH", "RECRYSTALLIZE",
    "PARTITION", "TRITURATE", "YIELD", "PH", "STIR", "CONCENTRATE", "MAKESOLUTION",
    "DRYSOLUTION", "COLLECTLAYER", "SETTEMPERATURE", "WAIT", "PHASESEPARATION",
    "DRYSOLID", "DEGAS", "MICROWAVE", "SONICATE", "COLUMN", "DISTILL",
    "EVAPORATE", "TRANSFER",
}

ALLOWED_ACTIONS_STR = ", ".join(sorted(ALLOWED_ACTIONS))


# --------------------- Shared legend inlining (from RL builder) ---------------------


def inline_legend(text: Optional[str], legend: Dict[str, str]) -> str:
    """
    Aggressive inline legend normalization:
      1. Pre-clean duplicated Name+ID combinations
         (e.g., 'X ($6$) (Y, X ($6$))' -> 'Y, X ($6$)').
      2. Canonicalize everything into the 'Value ($ID$)' form
         (using masking to prevent cross-contamination during replacement).
      3. Globally fix redundant parentheses:
         '($3$))' -> '($3$)'.
    """
    if not legend or not text:
        return text or ""

    out = text

    # Pre-clean: the same ID appears twice in one span
    for key in legend.keys():
        esc_key = re.escape(key)
        pattern_dup = rf"([^\(\n]*?)\(\s*{esc_key}\s*\)\s*\(([^\)]*{esc_key}[^\)]*)\)"
        out = re.sub(pattern_dup, r"\2", out)

    # Main inlining pass: normalize to the 'Value ($ID$)' form
    sorted_keys = sorted(legend.keys(), key=len, reverse=True)
    for key in sorted_keys:
        if key not in out:
            continue

        val = legend[key]
        canonical = f"{val} ({key})"

        mask = f"__MASK_{uuid.uuid4().hex[:8]}__"
        esc_val = re.escape(val)
        esc_key = re.escape(key)

        # Pattern 1: Value first, e.g. 'water ($6$)' / 'water$6$' / 'water( $6$'
        p1 = rf"{esc_val}(?:\s|[\(])*{esc_key}(?:\))?"
        out = re.sub(p1, mask, out, flags=re.IGNORECASE)

        # Pattern 2: Key first, e.g. '$6$ (water)' / '$6$ water'
        p2 = rf"{esc_key}(?:\s|[\(])*{esc_val}(?:\))?"
        out = re.sub(p2, mask, out, flags=re.IGNORECASE)

        # Pattern 3: bare '$6$'
        out = out.replace(key, mask)

        # Restore to the canonical form
        out = out.replace(mask, canonical)

    # Global parenthesis fix: '($3$))' / '($3$)))' -> '($3$)'
    out = re.sub(r"\(\s*(\$-?\d+\$)\s*\)\s*\)+", r"(\1)", out)

    return out

# --------------------- GRPO-style Prompt Builders ---------------------

def build_ordering_prompt(rec: Dict[str, Any]) -> str:
    """
    ordering:
    - Strengthen the <thought>/<answer> template.
    - Only allow comma-separated step_ids inside <answer>.
    """
    legend = rec.get("legend") or {}
    ctx = inline_legend(rec.get("context", ""), legend)
    q = inline_legend(rec.get("question", ""), legend)
    steps = rec.get("steps_to_order") or []

    steps_txt = "\n".join(
        f"  {s.get('step_id', '')}: {inline_legend(s.get('description', ''), legend)}"
        for s in steps
    )

    return (
        "### Instruction:\n"
        "You are an expert chemist. Analyze the experimental context and determine the correct sequence of operations.\n\n"
        "### Context:\n"
        f"{ctx}\n\n"
        "### Task:\n"
        f"{q}\n\n"
        "### Steps to Order:\n"
        f"{steps_txt}\n\n"
        "### Response Format:\n"
        "You MUST answer using the following XML-style structure:\n"
        "<thought>\n"
        "Explain your chemical reasoning for the sequence (e.g., activation before reaction, quenching before extraction).\n"
        "</thought>\n"
        "<answer>\n"
        "comma-separated list of step_ids in the correct order (e.g., 1, 0, 2)\n"
        "</answer>\n"
        "- Inside <answer>, output ONLY the ordered step_ids and nothing else.\n"
        "- Do NOT include any additional text before <thought> or after </answer>."
    ).strip()


def build_contrastive_choice_prompt(rec: Dict[str, Any]) -> str:
    """
    contrastive_choice:
    - Strengthen the <thought>/<answer> template.
    - Only allow a single integer index inside <answer>.
    """
    legend = rec.get("legend") or {}
    ctx = inline_legend(rec.get("context", ""), legend)
    q = inline_legend(rec.get("question", ""), legend)
    options = rec.get("options") or []
    clean_options = [inline_legend(opt, legend) for opt in options]

    opts_lines = [f"  {i}: {opt}" for i, opt in enumerate(clean_options)]
    opts_txt = "\n".join(opts_lines)

    return (
        "### Instruction:\n"
        "You are an expert chemist. Select the correct option based on the experimental context.\n\n"
        "### Context:\n"
        f"{ctx}\n\n"
        "### Question:\n"
        f"{q}\n\n"
        "### Options:\n"
        f"{opts_txt}\n\n"
        "### Response Format:\n"
        "You MUST answer using the following XML-style structure:\n"
        "<thought>\n"
        "Analyze each option and eliminate incorrect ones based on the context.\n"
        "</thought>\n"
        "<answer>\n"
        "INTEGER_INDEX_HERE\n"
        "</answer>\n"
        "- Inside <answer>, output ONLY a single integer index (0, 1, 2, ...).\n"
        "- Do NOT include any additional text before <thought> or after </answer>."
    ).strip()


def build_validation_prompt(rec: Dict[str, Any], task_name: str) -> str:
    """
    step_validation / condition_validation:
    - Strengthen the <thought>/<answer> template.
    - Only allow YES / NO inside <answer>.
    """
    legend = rec.get("legend") or {}
    ctx = inline_legend(rec.get("context", ""), legend)
    q = inline_legend(rec.get("question", ""), legend)

    return (
        "### Instruction:\n"
        f"You are an expert chemist. {task_name}\n\n"
        "### Context:\n"
        f"{ctx}\n\n"
        "### Question:\n"
        f"{q}\n\n"
        "### Response Format:\n"
        "You MUST answer using the following XML-style structure:\n"
        "<thought>\n"
        "Explain your reasoning based on chemical principles (e.g., compatibility, stoichiometry, safety).\n"
        "</thought>\n"
        "<answer>\n"
        "YES_OR_NO_HERE\n"
        "</answer>\n"
        "- Inside <answer>, output ONLY a single token: YES or NO (uppercase).\n"
        "- Do NOT include any additional text before <thought> or after </answer>."
    ).strip()


def build_step_completion_prompt(rec: Dict[str, Any]) -> str:
    """
    step_completion:
    - Explicitly provide the allowed actions.
    - Strengthen the <thought>/<answer> template; the content inside <answer> must be a single JSON object.
    - Clearly explain the typical format and value type for each slot.
    """
    legend = rec.get("legend") or {}
    ctx = inline_legend(rec.get("context", ""), legend)
    q = rec.get("question") or {}
    before = inline_legend(q.get("before", ""), legend)
    after = inline_legend(q.get("after", ""), legend)

    return (
        "### Instruction:\n"
        "You are an expert chemist. A step is missing in the experimental procedure. "
        "Predict the missing action and its details.\n\n"
        "### Context:\n"
        f"{ctx}\n\n"
        "### Fragment Before:\n"
        f"{before}\n\n"
        "### Fragment After:\n"
        f"{after}\n\n"
        "### Allowed actions (action space):\n"
        f"{ALLOWED_ACTIONS_STR}\n\n"
        "### Response Format:\n"
        "You MUST answer using the following XML-style structure:\n"
        "<thought>\n"
        "Infer the missing step (ONE of the allowed actions) and justify how it bridges "
        "the gap between the fragments.\n"
        "</thought>\n"
        "<answer>\n"
        "{\n"
        "  \"action\": \"ONE_OF_ALLOWED_ACTIONS\",\n"
        "  \"slots\": {\n"
        "    \"reagent\": \"$1$\",\n"
        "    \"amount_value\": 10,\n"
        "    \"amount_unit\": \"mL\"\n"
        "  }\n"
        "}\n"
        "</answer>\n"
        "Notes:\n"
        "- The entire content inside <answer> MUST be a single valid JSON object.\n"
        "- Do NOT include any text before the opening '{' or after the closing '}'.\n"
        "- The \"action\" field MUST be one of the allowed actions listed above.\n"
        "- All reagents MUST be referred to by their placeholder IDs such as \"$1$\", "
        "not by full chemical names.\n"
        "- Use only the allowed slot keys compatible with the step_completion schema.\n\n"
        "### Slot semantics & examples:\n"
        "- \"reagent\": a placeholder ID for the chemical being manipulated.\n"
        "    Example: \"reagent\": \"$1$\" or \"reagent\": \"$3$\".\n"
        "- \"amount_value\" (number) and \"amount_unit\" (string): quantity of a reagent.\n"
        "    Examples:\n"
        "      \"amount_value\": 10, \"amount_unit\": \"mL\"\n"
        "      \"amount_value\": 0.5, \"amount_unit\": \"mmol\"\n"
        "- \"duration_value\" (number) and \"duration_unit\" (string): reaction time.\n"
        "    Examples:\n"
        "      \"duration_value\": 30, \"duration_unit\": \"min\"\n"
        "      \"duration_value\": 2, \"duration_unit\": \"h\"\n"
        "- \"temperature_value\" (number) and \"temperature_unit\" (string): temperature.\n"
        "    Examples:\n"
        "      \"temperature_value\": 80, \"temperature_unit\": \"C\"\n"
        "      \"temperature_value\": 0, \"temperature_unit\": \"C\"\n"
        "- \"duration_token\": a duration placeholder token when the original text uses "
        "a time token instead of a numeric value.\n"
        "    Example: \"duration_token\": \"@11@\".\n"
        "- \"temperature_token\": a temperature placeholder token when the original text "
        "uses a temperature token instead of a numeric value.\n"
        "    Example: \"temperature_token\": \"#10#\".\n"
        "- Omit any slot that is not relevant for the chosen action. "
        "For example, a simple FILTER step may only specify a reagent layer without "
        "time or temperature.\n"
    ).strip()


def build_rationalization_prompt(rec: Dict[str, Any]) -> str:
    """
    rationalization:
    - Wrap the response with <thought>/<answer>.
    - Require a 2–4 sentence explanation in English inside <answer>.
    """
    legend = rec.get("legend") or {}
    ctx = inline_legend(rec.get("context", ""), legend)
    q = inline_legend(rec.get("question", ""), legend)

    return (
        "### Instruction:\n"
        "You are an expert chemist. Provide a mechanistic or strategic explanation for the observed procedure.\n\n"
        "### Context:\n"
        f"{ctx}\n\n"
        "### Question:\n"
        f"{q}\n\n"
        "### Response Format:\n"
        "You MUST answer using the following XML-style structure:\n"
        "<thought>\n"
        "Break down the chemical principles involved (e.g., roles of reagents, conditions, intermediates).\n"
        "</thought>\n"
        "<answer>\n"
        "2–4 sentences in English that clearly explain the rationale.\n"
        "</answer>\n"
        "- Inside <answer>, provide ONLY the final 2–4 sentence explanation (no bullet points, no lists).\n"
        "- Do NOT include any additional text before <thought> or after </answer>."
    ).strip()


def build_input_for_record(rec: Dict[str, Any]) -> str:
    """
    Unified entry point: construct a GRPO-training-style prompt based on `task_type`.
    """
    t = rec.get("task_type")
    if t == "ordering":
        return build_ordering_prompt(rec)
    elif t == "contrastive_choice":
        return build_contrastive_choice_prompt(rec)
    elif t == "step_validation":
        return build_validation_prompt(
            rec,
            "Validate whether the described step is scientifically appropriate given the context.",
        )
    elif t == "condition_validation":
        return build_validation_prompt(
            rec,
            "Evaluate if the experimental conditions (temperature, time, stoichiometry, etc.) are reasonable.",
        )
    elif t == "step_completion":
        return build_step_completion_prompt(rec)
    elif t == "rationalization":
        return build_rationalization_prompt(rec)
    else:
        raise ValueError(f"Unknown task_type: {t}")


def build_grpo_prompt(rec: Dict[str, Any]) -> str:
    """
    Semantic alias: entry point for GRPO prompt construction.
    """
    return build_input_for_record(rec)

# --------------------- Helpers for parsing GRPO outputs ---------------------

_ANSWER_BLOCK_RE = re.compile(
    r"<answer>\s*(.*?)\s*</answer>",
    re.IGNORECASE | re.DOTALL,
)


def extract_answer_block(text: str) -> str:
    """
    Extract the <answer>...</answer> block from the full generated text.
    If no <answer> tag is found, fall back to the stripped full text.
    """
    if not isinstance(text, str):
        return ""
    m = _ANSWER_BLOCK_RE.search(text)
    if m:
        return m.group(1).strip()
    return text.strip()

def _parse_ordering_from_answer(rec: Dict[str, Any], ans: str, ordering_key: str) -> Dict[str, Any]:
    """
    Parse ordering outputs (aligned with SFT-path behavior):
    - First match by step_id (e.g., "0", "1", "2", ...).
    - Then map numeric indices back to step_id.
    - If no valid id is found, return an empty list.
    - If only a subset is found, append the remaining step_ids at the end.
    """
    steps = rec.get("steps_to_order") or []
    expected = [str(s.get("step_id", "")) for s in steps]

    tokens = re.findall(r"[A-Za-z0-9_\-]+", ans)
    seq: List[str] = []
    seen = set()

    # Directly match step_id strings
    for tok in tokens:
        if tok in expected and tok not in seen:
            seq.append(tok)
            seen.add(tok)

    # Numeric index -> step_id
    for tok in tokens:
        if tok.isdigit():
            idx = int(tok)
            if 0 <= idx < len(expected):
                sid = expected[idx]
                if sid not in seen:
                    seq.append(sid)
                    seen.add(sid)

    # Complete parse failure: mark directly as an empty list
    if not seq:
        return {ordering_key: []}

    # Partial prediction found: append any missing ids
    for eid in expected:
        if eid not in seen:
            seq.append(eid)

    return {ordering_key: seq}

def _parse_contrastive_from_answer(rec: Dict[str, Any], ans: str, probs_mode: str) -> Dict[str, Any]:
    """
    Parse contrastive_choice outputs (aligned with SFT-path behavior):
    - Extract the first integer from <answer>.
    - Map it to an options index.
    - If the index is invalid (or missing), use idx = -1 and choice = "".
    - probs: one-hot / uniform.
    """
    opts = rec.get("options") or []
    n = len(opts)
    idx = -1  # Default: treat as invalid

    if n <= 0:
        return {
            "predicted_choice": "",
            "predicted_option_idx": -1,
            "probs": [],
        }

    m = re.search(r"-?\d+", ans)
    if m:
        try:
            idx = int(m.group(0))
        except Exception:
            idx = -1

    if not (0 <= idx < n):
        idx = -1

    choice = opts[idx] if (0 <= idx < n) else ""

    if probs_mode == "uniform":
        probs = [1.0 / n] * n
    else:
        probs = [0.0] * n
        if 0 <= idx < n:
            probs[idx] = 1.0

    return {
        "predicted_choice": choice,
        "predicted_option_idx": idx,
        "probs": probs,
    }

def _parse_binary_from_answer(ans: str, emit_legacy: bool, threshold: float) -> Dict[str, Any]:
    """
    Parse step_validation / condition_validation outputs:
    - Use YES / NO as the label.
    - Since a probability cannot be reliably extracted from free text, set score to 0.5
      (aligned with SFT gen-mode behavior).
    """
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
    out: Dict[str, Any] = {"score": score, "label": bool(label)}
    if emit_legacy:
        out["predicted_label"] = out["label"]
        out["prob_positive"] = score
    return out

def _extract_json_from_answer(ans: str) -> Any:
    """
    Try to extract a JSON object from the <answer> text (for step_completion).
    Strategy:
      1. First look for the first {...} inside a ```json ... ``` or ``` ... ``` code block.
      2. If not found, look for the first {...} in the full text.
      3. Return None if parsing fails.
    """
    text = ans.strip()

    code_block = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if code_block:
        snippet = code_block.group(1)
        try:
            return json.loads(snippet)
        except Exception:
            pass

    brace_match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if brace_match:
        snippet = brace_match.group(0)
        try:
            return json.loads(snippet)
        except Exception:
            pass

    return None

def _parse_step_completion_from_answer(
    rec: Dict[str, Any],
    ans: str,
    post_step_completion_fn: Optional[Callable[[Dict[str, Any], Dict[str, Any]], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Parse step_completion outputs:
    - Extract a JSON object from <answer>.
    - If post_step_completion_fn is provided, call it for canonicalization
      (it is recommended to reuse your existing function).
    - Otherwise, return raw_obj or an empty dict.
    """
    raw_obj = _extract_json_from_answer(ans)
    if not isinstance(raw_obj, dict):
        raw_obj = {}

    if post_step_completion_fn is not None:
        return post_step_completion_fn(raw_obj, rec)

    return raw_obj

def _parse_rationalization_from_answer(ans: str) -> Dict[str, Any]:
    """
    Parse rationalization outputs:
    - Directly treat the text inside <answer> as gold_rationale.
    - If you have normalize_rationale_text, you can wrap another layer outside.
    """
    rat = (ans or "").strip()
    return {"gold_rationale": rat}

def parse_grpo_output(
    rec: Dict[str, Any],
    raw_output: str,
    ordering_key: str = "predicted_order",
    probs_mode: str = "gen",
    emit_legacy_binary: bool = False,
    binary_threshold: float = 0.5,
    post_step_completion_fn: Optional[Callable[[Dict[str, Any], Dict[str, Any]], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Unified entry point: parse a GRPO-style model output into a benchmark-aligned prediction.

    Args:
      rec: A raw benchmark sample record (including task_type, steps_to_order, options, legend, etc.).
      raw_output: The model's full generated text (including <thought>/<answer>).
      ordering_key: The JSON key used for the ordering task (usually "predicted_order").
      probs_mode: Probability mode for contrastive_choice ("gen" / "uniform", etc.).
      emit_legacy_binary: Whether to additionally emit predicted_label/prob_positive for binary tasks.
      binary_threshold: Currently unused directly (score is fixed at 0.5); kept for API compatibility.
      post_step_completion_fn: Optional step_completion canonicalizer, e.g. your existing post_step_completion.

    Returns:
      prediction: A dict that can be written directly to predictions.jsonl for use by the evaluation script.
    """
    ttype = rec.get("task_type")
    ans = extract_answer_block(raw_output)

    if ttype == "ordering":
        return _parse_ordering_from_answer(rec, ans, ordering_key)
    if ttype == "contrastive_choice":
        return _parse_contrastive_from_answer(rec, ans, probs_mode)
    if ttype in ("step_validation", "condition_validation"):
        return _parse_binary_from_answer(ans, emit_legacy_binary, binary_threshold)
    if ttype == "step_completion":
        return _parse_step_completion_from_answer(rec, ans, post_step_completion_fn)
    if ttype == "rationalization":
        return _parse_rationalization_from_answer(ans)

    return {}
