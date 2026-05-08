#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
chemreason.sft_unified

Core utilities for ChemReason-Bench:
- Unified prompt builders (shared templates for SFT / RL)
- CoT wrapping (<thought>/<answer>)
- Construction of SFT (input, output) pairs from benchmark prompt/answer records

This file is an extracted version of the function/constant portion from your original
"ChemReason-Bench -> SFT JSONL (aligned with RL prompts)" script,
with the command-line and file I/O logic removed.
"""

from __future__ import annotations

import json
import re
import uuid
from typing import Any, Dict, List, Tuple, Optional


# ---------- Text Processing Utilities ----------

_ID_RE = re.compile(r"\$-?\d+\$")


def inline_legend(text: Optional[str], legend: Dict[str, str]) -> str:
    """
    Aggressive inline legend normalization:
      1. Pre-clean duplicated Name+ID combinations
         (e.g., 'X ($6$) (Y, X ($6$))' -> 'Y, X ($6$)').
      2. Canonicalize everything into the 'Value ($ID$)' form
         (using masking to prevent cross-contamination during replacement).
      3. Globally fix redundant parentheses:
         '($3$))' -> '($3$)'

    Parameters
    ----------
    text : Optional[str]
        Original text (context / question / step description, etc.)
    legend : Dict[str, str]
        Benchmark legend dictionary: placeholder -> name

    Returns
    -------
    str
        Text after placeholder inlining
    """
    if not legend or not text:
        return text or ""

    out = text

    # Pre-cleaning: the same ID appears twice in one span
    for key in legend.keys():
        esc_key = re.escape(key)
        # pattern: [some text before] ( $6$ ) ( [content inside that also contains $6$] )
        pattern_dup = rf"([^\(\n]*?)\(\s*{esc_key}\s*\)\s*\(([^\)]*{esc_key}[^\)]*)\)"
        out = re.sub(pattern_dup, r"\2", out)

    # Formal inlining: normalize to 'Value ($ID$)'
    sorted_keys = sorted(legend.keys(), key=len, reverse=True)
    for key in sorted_keys:
        if key not in out:
            continue

        val = legend[key]
        canonical = f"{val} ({key})"

        # Local mask to prevent this round of replacement from interfering with the next
        mask = f"__MASK_{uuid.uuid4().hex[:8]}__"
        esc_val = re.escape(val)
        esc_key = re.escape(key)

        # Pattern 1: Value comes first, e.g. 'water ($6$)' / 'water$6$' / 'water( $6$'
        p1 = rf"{esc_val}(?:\s|[\(])*{esc_key}(?:\))?"
        out = re.sub(p1, mask, out, flags=re.IGNORECASE)

        # Pattern 2: Key comes first, e.g. '$6$ (water)' / '$6$ water'
        p2 = rf"{esc_key}(?:\s|[\(])*{esc_val}(?:\))?"
        out = re.sub(p2, mask, out, flags=re.IGNORECASE)

        # Pattern 3: bare '$6$'
        out = out.replace(key, mask)

        # Restore in canonical form
        out = out.replace(mask, canonical)

    # Global parenthesis fix: '($3$))' / '($3$)))' -> '($3$)'
    out = re.sub(r"\(\s*(\$-?\d+\$)\s*\)\s*\)+", r"(\1)", out)

    return out


def format_cot_output(answer: str, explanation: str) -> str:
    """
    Wrap ground-truth into <thought>...</thought> and <answer>...</answer>.
    """
    if explanation:
        return f"<thought>\n{explanation}\n</thought>\n<answer>\n{answer}\n</answer>"
    else:
        return f"<answer>\n{answer}\n</answer>"


# ---------- Global Action Space (shared with RL / inference) ----------

ALLOWED_ACTIONS = {
    "ADD", "WASH", "FILTER", "EXTRACT", "REFLUX", "QUENCH", "RECRYSTALLIZE",
    "PARTITION", "TRITURATE", "YIELD", "PH", "STIR", "CONCENTRATE", "MAKESOLUTION",
    "DRYSOLUTION", "COLLECTLAYER", "SETTEMPERATURE", "WAIT", "PHASESEPARATION",
    "DRYSOLID", "DEGAS", "MICROWAVE", "SONICATE", "COLUMN", "DISTILL",
    "EVAPORATE", "TRANSFER",
}
ALLOWED_ACTIONS_STR = ", ".join(sorted(ALLOWED_ACTIONS))


# ---------- Prompt Builders (EXACTLY match RL prompts) ----------

def build_ordering_prompt(p: Dict[str, Any]) -> str:
    """
    ordering:
    - Strengthen the XML-style <thought>/<answer> template.
    - Only allow comma-separated step_ids inside <answer>.
    """
    legend = p.get("legend") or {}
    ctx = inline_legend(p.get("context", ""), legend)
    q = inline_legend(p.get("question", ""), legend)
    steps = p.get("steps_to_order") or []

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


def build_contrastive_choice_prompt(p: Dict[str, Any]) -> str:
    """
    contrastive_choice:
    - Strengthen the XML-style <thought>/<answer> template.
    - Only allow a single integer index inside <answer>.
    """
    legend = p.get("legend") or {}
    ctx = inline_legend(p.get("context", ""), legend)
    q = inline_legend(p.get("question", ""), legend)
    options = p.get("options") or []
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


def build_validation_prompt(p: Dict[str, Any], task_name: str) -> str:
    """
    step_validation / condition_validation:
    - Strengthen the XML-style <thought>/<answer> template.
    - Only allow YES / NO inside <answer>.
    """
    legend = p.get("legend") or {}
    ctx = inline_legend(p.get("context", ""), legend)
    q = inline_legend(p.get("question", ""), legend)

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


def build_rationalization_prompt(p: Dict[str, Any]) -> str:
    """
    rationalization:
    - Wrap the response with XML-style <thought>/<answer>.
    - Require a 2–4 sentence explanation in English inside <answer>.
    """
    legend = p.get("legend") or {}
    ctx = inline_legend(p.get("context", ""), legend)
    q = inline_legend(p.get("question", ""), legend)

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


# ---------- Per-Task-Type Builders (SFT: prompt + CoT answer) ----------

def build_ordering_io(p: Dict[str, Any], a: Dict[str, Any]) -> Tuple[str, str]:
    input_text = build_ordering_prompt(p)

    gt = a["ground_truth"]
    correct_order = gt["correct_order"]
    expl = gt.get("gold_explanation", "")

    output_ans = ", ".join(correct_order)
    output_text = format_cot_output(output_ans, expl)
    return input_text, output_text


def build_step_validation_io(p: Dict[str, Any], a: Dict[str, Any]) -> Tuple[str, str]:
    input_text = build_validation_prompt(
        p,
        "Validate whether the described step is scientifically appropriate given the context."
    )

    gt = a["ground_truth"]
    label = bool(gt["label"])
    expl = str(gt.get("explanation_private", "")).strip()

    output_ans = "YES" if label else "NO"
    output_text = format_cot_output(output_ans, expl)
    return input_text, output_text


def build_condition_validation_io(p: Dict[str, Any], a: Dict[str, Any]) -> Tuple[str, str]:
    input_text = build_validation_prompt(
        p,
        "Evaluate if the experimental conditions (temperature, time, stoichiometry, etc.) are reasonable."
    )

    gt = a["ground_truth"]
    label = bool(gt["label"])
    expl = str(gt.get("explanation_private", "")).strip()

    output_ans = "YES" if label else "NO"
    output_text = format_cot_output(output_ans, expl)
    return input_text, output_text


def build_step_completion_io(p: Dict[str, Any], a: Dict[str, Any]) -> Tuple[str, str]:
    input_text = build_step_completion_prompt(p)

    gt = a["ground_truth"]
    action = gt.get("action", "")
    slots = gt.get("slots") or {}
    expl = gt.get("description_private", "") or ""

    # The ground-truth answer is JSON
    output_ans = json.dumps({"action": action, "slots": slots}, ensure_ascii=False)
    if not expl:
        q = p.get("question") or {}
        before = inline_legend(q.get("before", "") or "", p.get("legend") or {})
        after = inline_legend(q.get("after", "") or "", p.get("legend") or {})
        expl = (
            f"The procedure transitions from '{before[:30]}...' to '{after[:30]}...'. "
            f"The missing logical step is an {action} operation that connects these fragments."
        )

    output_text = format_cot_output(output_ans, expl)
    return input_text, output_text


def build_rationalization_io(p: Dict[str, Any], a: Dict[str, Any]) -> Tuple[str, str]:
    input_text = build_rationalization_prompt(p)

    gt = a["ground_truth"]
    rationale = str(gt.get("gold_rationale", "")).strip()
    thought_stub = "Analyzing the chemical roles of reagents, conditions, and intermediates..."

    output_text = format_cot_output(rationale, thought_stub)
    return input_text, output_text


def build_contrastive_choice_io(p: Dict[str, Any], a: Dict[str, Any]) -> Tuple[str, str]:
    input_text = build_contrastive_choice_prompt(p)

    legend = p.get("legend") or {}
    options = p.get("options") or []
    clean_options = [inline_legend(opt, legend) for opt in options]

    gt = a["ground_truth"]
    correct_idx = int(gt["correct_option_idx"])
    distractors = gt.get("distractor_explanations", {})

    thought_parts: List[str] = []
    if distractors:
        thought_parts.append("Analysis of options:")
        for k, v in distractors.items():
            k_clean = inline_legend(k, legend)
            thought_parts.append(f"- {k_clean}: {v}")
    if not thought_parts:
        thought_parts.append(f"Identifying the correct option among: {', '.join(clean_options)}.")

    explanation = "\n".join(thought_parts)
    output_ans = str(correct_idx)
    output_text = format_cot_output(output_ans, explanation)
    return input_text, output_text


def build_io_for_pair(p: Dict[str, Any], a: Dict[str, Any]) -> Tuple[str, str]:
    """
    Given a benchmark prompt record p and its corresponding answer record a,
    produce the (input, output) text pair required for SFT.

    The prompt template and output format here are aligned with RL:
    - input: instruction + context + question + options, etc., with `<thought>/<answer>` guidance
    - output: `<thought>...</thought>\n<answer>...`

    Parameters
    ----------
    p : Dict[str, Any]
        One record from benchmark prompts.jsonl
    a : Dict[str, Any]
        The corresponding task_id record from benchmark answers.jsonl

    Returns
    -------
    Tuple[str, str]
        (input_text, output_text)
    """
    ttype = p.get("task_type")
    if ttype == "ordering":
        return build_ordering_io(p, a)
    elif ttype == "step_validation":
        return build_step_validation_io(p, a)
    elif ttype == "condition_validation":
        return build_condition_validation_io(p, a)
    elif ttype == "step_completion":
        return build_step_completion_io(p, a)
    elif ttype == "rationalization":
        return build_rationalization_io(p, a)
    elif ttype == "contrastive_choice":
        return build_contrastive_choice_io(p, a)
    else:
        raise ValueError(f"Unknown task_type: {ttype}")


__all__ = [
    "inline_legend",
    "format_cot_output",
    "ALLOWED_ACTIONS",
    "ALLOWED_ACTIONS_STR",
    "build_ordering_prompt",
    "build_contrastive_choice_prompt",
    "build_validation_prompt",
    "build_step_completion_prompt",
    "build_rationalization_prompt",
    "build_ordering_io",
    "build_step_validation_io",
    "build_condition_validation_io",
    "build_step_completion_io",
    "build_rationalization_io",
    "build_contrastive_choice_io",
    "build_io_for_pair",
]
