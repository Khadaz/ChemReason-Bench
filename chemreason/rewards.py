#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
ChemReason-Bench Rewards & Parsing Module (GRPO-aligned)

- Per-sample reward functions for all six task types.
- Robust parsing of raw model outputs into structured predictions,
  borrowing post-processing logic from the offline prediction script
  (ordering / contrastive_choice / step_completion / rationalization).

Patched version:
1. Step-completion JSON answer is now correctly parsed:
   - If <answer> contains {"action": "...", "slots": {...}}, we use it directly.
2. All tasks now preferentially parse inside <answer>...</answer>:
   - Reduces interference from <thought> and examples in the prompt.
3. Tests at the bottom are aligned with the current 0/1 reward definitions.
"""

from __future__ import annotations

import logging
import re
import string
from collections import Counter
from typing import Any, Optional, Dict, List, Tuple

logger = logging.getLogger(__name__)

# ============================================================================
# Shared chemistry / schema helpers (borrowed from prediction script)
# ============================================================================

# Allowed actions for step_completion
ALLOWED_ACTIONS = {
    "ADD",
    "WASH",
    "FILTER",
    "EXTRACT",
    "REFLUX",
    "QUENCH",
    "RECRYSTALLIZE",
    "PARTITION",
    "TRITURATE",
    "YIELD",
    "PH",
    "STIR",
    "CONCENTRATE",
    "MAKESOLUTION",
    "DRYSOLUTION",
    "COLLECTLAYER",
    "SETTEMPERATURE",
    "WAIT",
    "PHASESEPARATION",
    "DRYSOLID",
    "DEGAS",
    "MICROWAVE",
    "SONICATE",
    "COLUMN",
    "DISTILL",
    "EVAPORATE",
    "TRANSFER",
}

# ---------------- Unit normalization used in canonicalize_slots ----------------

DEFAULT_UCUM: Dict[str, str] = {
    # volume
    "μl": "uL",
    "µl": "uL",
    "ul": "uL",
    "μL": "uL",
    "µL": "uL",
    "ul.": "uL",
    "ul ": "uL",
    "ul. ": "uL",
    "ul.  ": "uL",
    "ul   ": "uL",
    "ul    ": "uL",
    "ul     ": "uL",
    "ul      ": "uL",
    "ul       ": "uL",
    "uL": "uL",
    "ml": "mL",
    "mL": "mL",
    "l": "L",
    "liter": "L",
    "litre": "L",
    "ltrs": "L",
    "L": "L",
    # mass
    "mg": "mg",
    "g": "g",
    "kg": "kg",
    "µg": "ug",
    "μg": "ug",
    "ug": "ug",
    "ng": "ng",
    # amount
    "mol": "mol",
    "mmol": "mmol",
    "µmol": "umol",
    "μmol": "umol",
    "umol": "umol",
    "mole": "mol",
    "moles": "mol",
    # time
    "s": "s",
    "sec": "s",
    "secs": "s",
    "second": "s",
    "seconds": "s",
    "min": "min",
    "mins": "min",
    "minute": "min",
    "minutes": "min",
    "h": "h",
    "hr": "h",
    "hour": "h",
    "hours": "h",
    # temperature
    "°c": "C",
    "c": "C",
    "celsius": "C",
    "°f": "F",
    "f": "F",
    "k": "K",
    "C": "C",
    "F": "F",
    "K": "K",
    # concentration
    "m": "M",
    "M": "M",
    "n": "N",
    "N": "N",
}

def norm_unit(u: str) -> str:
    """Simple UCUM-style normalization for canonicalize_slots."""
    if not isinstance(u, str):
        return u
    key_lower = u.strip().lower()
    return DEFAULT_UCUM.get(key_lower, u.strip())

_AMOUNT_RE = re.compile(r"([0-9]*\.?[0-9]+)\s*([a-zA-Z°µμ%]+)")

def parse_amount_blob(s: str) -> Optional[Tuple[float, str]]:
    """
    Extract first '<number> <unit>' from something like '10 mL water' -> (10.0, 'mL').
    """
    if not isinstance(s, str):
        return None
    m = _AMOUNT_RE.search(s)
    if not m:
        return None
    try:
        val = float(m.group(1))
    except ValueError:
        return None
    unit = norm_unit(m.group(2))
    return val, unit


PLACEHOLDER_RE = re.compile(r"\$-?\d+\$")

def _normalize_name(s: str) -> str:
    """Lowercase, drop parentheses text, strip non-alnum except basic tokens."""
    if not isinstance(s, str):
        return ""
    s = s.lower()
    s = re.sub(r"\([^)]*\)", " ", s)  # remove (...) comments
    s = re.sub(r"[^a-z0-9\+\-\[\]\.,/ ]", " ", s)  # keep basic chem tokens
    s = re.sub(r"\s+", " ", s).strip()
    return s


def build_legend_maps(legend: Dict[str, str]) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Return (id2name, name2id) with normalized names."""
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
    """Map 'water' -> '$7$' if legend says so. If already '$7$', keep it."""
    if isinstance(val, str):
        # if it already contains a placeholder, keep it
        m = PLACEHOLDER_RE.search(val)
        if m:
            return m.group(0)
        nn = _normalize_name(val)
        if nn in name2id:
            return name2id[nn]
    return val


ALIASES_TO_REAGENT = {
    "reactant",
    "substrate",
    "nucleophile",
    "base",
    "acid",
    "solvent",
    "reagent",
    "chemical",
    "chemical_id",
    "with_chemical",
    "wash_with",
    "drying_agent",
    "solid_dry_with",
    "dry_agent",
    "dry_with",
}

SLOT_WHITELIST = {
    "reagent",
    "amount_value",
    "amount_unit",
    "duration_value",
    "duration_unit",
    "temperature_value",
    "temperature_unit",
    "duration_token",
    "temperature_token",
}

TIME_UNITS = {"s", "min", "h"}
TEMP_UNITS = {"C", "F", "K"}


def _migrate_amount_to_duration(out: Dict[str, Any]) -> None:
    """If amount_unit is actually a time unit, migrate to duration slots."""
    if out.get("amount_unit") in TIME_UNITS:
        out["duration_value"] = out.get("amount_value")
        out["duration_unit"] = out.get("amount_unit")
        out.pop("amount_value", None)
        out.pop("amount_unit", None)

def _sanitize_units(out: Dict[str, Any]) -> None:
    # First, flatten all three unit fields into strings (or remove them)
    for k in ("amount_unit", "duration_unit", "temperature_unit"):
        if k not in out:
            continue
        v = out[k]

        # If the model returns a list, e.g. ["mg", "g"], take the first element
        if isinstance(v, list):
            v = v[0] if v else ""

        # If it is not a string, try to convert it to a string; if that fails, remove the key
        if not isinstance(v, str):
            try:
                v = str(v)
            except Exception:
                out.pop(k, None)
                continue

        # Apply original unit normalization logic
        v = norm_unit(v)
        # If it becomes empty after norm_unit, remove it as well
        if not v:
            out.pop(k, None)
        else:
            out[k] = v

    # Keep original amount_unit migration semantics below;
    # just extract unit first and make sure it is a string
    unit = out.get("amount_unit")
    if unit is None:
        return
    if not isinstance(unit, str):
        out.pop("amount_value", None)
        out.pop("amount_unit", None)
        return

    if unit not in {"mg","g","kg","ug","ng","uL","mL","L","mol","mmol","umol"}:
        if unit in TIME_UNITS:
            _migrate_amount_to_duration(out)
        elif unit in TEMP_UNITS:
            out["temperature_value"] = out.get("amount_value")
            out["temperature_unit"] = unit
            out.pop("amount_value", None)
            out.pop("amount_unit", None)
        else:
            out.pop("amount_value", None)
            out.pop("amount_unit", None)

def canonicalize_slots(slots: Dict[str, Any], legend: Dict[str, str]) -> Dict[str, Any]:
    """
    Canonicalize step_completion slots, mirroring the prediction script:

    - Merge various aliases into 'reagent' slot.
    - Use placeholders (e.g. '$1$') instead of concrete names where possible.
    - Split amounts into (amount_value, amount_unit).
    - Split temperature/time into *_value/*_unit or *_token.
    - Drop weird / non-primitive values.
    """
    slots = dict(slots or {})
    out: Dict[str, Any] = {}
    _, name2id = build_legend_maps(legend or {})

    # merge alias keys into 'reagent'
    for k, v in slots.items():
        key = k
        if isinstance(key, str) and key.lower() in ALIASES_TO_REAGENT:
            key = "reagent"
        out[key] = v

    # keys that are themselves placeholders: treat their value as amount string
    for k in list(out.keys()):
        if isinstance(k, str) and PLACEHOLDER_RE.fullmatch(k):
            val = out.pop(k)
            out["reagent"] = k
            parsed = parse_amount_blob(str(val))
            if parsed:
                out["amount_value"], out["amount_unit"] = parsed

    # parse common free-form keys like "amount", "temperature", "time"
    for key in list(out.keys()):
        low = key.lower()
        if low in {"amount", "volume", "mass", "quantity", "qty", "dose"} and isinstance(
            out[key], str
        ):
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

    # map reagent names to placeholders when legend is available
    for rk in list(out.keys()):
        if rk == "reagent" or rk.startswith("reagent_"):
            out[rk] = to_placeholder(out[rk], name2id)

    # sanitize units (UCUM-like)
    _sanitize_units(out)
    _migrate_amount_to_duration(out)

    # ensure numeric fields are floats where possible
    for num_key in ("amount_value", "duration_value", "temperature_value"):
        if num_key in out:
            try:
                out[num_key] = float(out[num_key])
            except Exception:
                out.pop(num_key, None)

    # detect token-based temperature / duration
    # NOTE: ChemReason-Bench convention:
    #   #10# -> temperature token
    #   @11@ -> duration token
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

    # final cleaning: only keep whitelisted / reagent-like slots
    cleaned: Dict[str, Any] = {}
    for k, v in out.items():
        if k == "reagent" or k.startswith("reagent_") or k in SLOT_WHITELIST:
            if isinstance(v, (str, int, float, bool)) or v is None:
                cleaned[k] = v
            else:
                cleaned[k] = str(v)
    return cleaned


# ============================================================================
# Rationalization token-level helpers
# ============================================================================

# Simple English stopwords for rationalization F1
ENGLISH_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "and",
        "or",
        "but",
        "if",
        "then",
        "else",
        "when",
        "at",
        "by",
        "for",
        "with",
        "about",
        "against",
        "between",
        "into",
        "through",
        "during",
        "before",
        "after",
        "above",
        "below",
        "to",
        "from",
        "up",
        "down",
        "in",
        "out",
        "on",
        "off",
        "over",
        "under",
        "again",
        "further",
        "once",
        "here",
        "there",
        "where",
        "why",
        "how",
        "all",
        "each",
        "few",
        "more",
        "most",
        "other",
        "some",
        "such",
        "no",
        "nor",
        "not",
        "only",
        "own",
        "same",
        "so",
        "than",
        "too",
        "very",
        "s",
        "t",
        "can",
        "will",
        "just",
        "don",
        "should",
        "now",
        "d",
        "ll",
        "m",
        "o",
        "re",
        "ve",
        "y",
        "ain",
        "aren",
        "couldn",
        "didn",
        "doesn",
        "hadn",
        "hasn",
        "haven",
        "isn",
        "ma",
        "mightn",
        "mustn",
        "needn",
        "shan",
        "shouldn",
        "wasn",
        "weren",
        "won",
        "wouldn",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "have",
        "has",
        "had",
        "having",
        "do",
        "does",
        "did",
        "doing",
        "would",
        "could",
        "might",
        "must",
        "shall",
        "this",
        "that",
        "these",
        "those",
        "i",
        "me",
        "my",
        "myself",
        "we",
        "our",
        "ours",
        "ourselves",
        "you",
        "your",
        "yours",
        "yourself",
        "yourselves",
        "he",
        "him",
        "his",
        "himself",
        "she",
        "her",
        "hers",
        "herself",
        "it",
        "its",
        "itself",
        "they",
        "them",
        "their",
        "theirs",
        "themselves",
        "what",
        "which",
        "who",
        "whom",
        "of",
    }
)


def normalize_text(text: str) -> str:
    """
    Normalize text for comparison.

    - Lowercase
    - Strip punctuation
    - Collapse whitespace
    """
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = " ".join(text.split())
    return text


def tokenize_for_f1(text: str, remove_stopwords: bool = True) -> List[str]:
    """
    Tokenize text for F1 computation.
    """
    text = normalize_text(text)
    tokens = text.split()

    if remove_stopwords:
        tokens = [t for t in tokens if t not in ENGLISH_STOPWORDS]

    return tokens


def compute_token_f1(pred_tokens: List[str], gold_tokens: List[str]) -> float:
    """
    Compute token-level F1 score.
    """
    if not pred_tokens and not gold_tokens:
        return 1.0  # Both empty → perfect match
    if not pred_tokens or not gold_tokens:
        return 0.0

    pred_counter = Counter(pred_tokens)
    gold_counter = Counter(gold_tokens)

    # Intersection (multiset)
    common = sum((pred_counter & gold_counter).values())

    precision = common / len(pred_tokens) if pred_tokens else 0.0
    recall = common / len(gold_tokens) if gold_tokens else 0.0

    if precision + recall == 0:
        return 0.0

    f1 = 2 * precision * recall / (precision + recall)
    return f1


# ============================================================================
# Unit normalization for slot F1 (reward side)
# ============================================================================

# UCUM unit normalization map (subset for common chemistry units)
UCUM_NORMALIZE: Dict[str, str] = {
    "ml": "mL",
    "milliliter": "mL",
    "milliliters": "mL",
    "millilitre": "mL",
    "l": "L",
    "liter": "L",
    "liters": "L",
    "litre": "L",
    "litres": "L",
    "g": "g",
    "gram": "g",
    "grams": "g",
    "mg": "mg",
    "milligram": "mg",
    "milligrams": "mg",
    "kg": "kg",
    "kilogram": "kg",
    "kilograms": "kg",
    "mol": "mol",
    "mole": "mol",
    "moles": "mol",
    "mmol": "mmol",
    "millimole": "mmol",
    "millimoles": "mmol",
    "m": "mol/L",
    "molar": "mol/L",
    "mm": "mmol/L",
    "millimolar": "mmol/L",
    "c": "°C",
    "celsius": "°C",
    "°c": "°C",
    "k": "K",
    "kelvin": "K",
    "min": "min",
    "minute": "min",
    "minutes": "min",
    "h": "h",
    "hr": "h",
    "hour": "h",
    "hours": "h",
    "s": "s",
    "sec": "s",
    "second": "s",
    "seconds": "s",
    "%": "%",
    "percent": "%",
    "eq": "eq",
    "equiv": "eq",
    "equivalent": "eq",
    "equivalents": "eq",
}

# Illegal unit patterns (would indicate parsing failure)
# NOTE: No longer treat "empty string" as illegal unit; empty unit is considered "no unit", will not trigger fatal.
ILLEGAL_UNIT_PATTERNS: List[str] = [
    r"^[a-z]{10,}$",  # Very long lowercase (probably not a unit)
]


def normalize_unit(unit: str) -> Optional[str]:
    """
    Normalize a unit string using UCUM conventions.

    Returns:
        - Normalized unit string (e.g. "ml" -> "mL") if valid or unknown-but-reasonable
        - "" for "no unit" / empty
        - None if unit is clearly illegal / nonsensical (triggers fatal)
    """
    if unit is None:
        return ""

    unit_str = str(unit).strip()
    if not unit_str:
        # Empty string: considered "no unit", not fatal
        return ""

    u_lower = unit_str.lower()

    # Check for illegal patterns (e.g., very long gibberish)
    for pattern in ILLEGAL_UNIT_PATTERNS:
        if re.match(pattern, u_lower):
            return None

    # Try normalization (by default return original case string to avoid too much information loss)
    return UCUM_NORMALIZE.get(u_lower, unit_str)


def compare_numeric_with_tolerance(
    pred_val: float,
    gold_val: float,
    abs_tol: float = 0.01,
    rel_tol: float = 0.05,
) -> bool:
    """
    Compare numeric values with tolerance.

    Returns True if values are within absolute OR relative tolerance.
    """
    if abs(pred_val - gold_val) <= abs_tol:
        return True
    if gold_val != 0 and abs(pred_val - gold_val) / abs(gold_val) <= rel_tol:
        return True
    return False


def compute_slot_f1(pred_slots: dict, gold_slots: dict) -> Tuple[float, bool]:
    """
    Compute slot-level F1 for step_completion task.

    Handles:
    - Reagent placeholders (multiset comparison)
    - Numeric slots (amount, time, temperature) with tolerance
    - Token fields (exact match)

    Args:
        pred_slots: Predicted slots dict.
        gold_slots: Gold slots dict.

    Returns:
        Tuple of (f1_score, fatal_error_flag).
    """
    fatal = False
    matches = 0.0
    pred_count = 0
    gold_count = 0

    # Get all keys
    all_keys = set(pred_slots.keys()) | set(gold_slots.keys())

    for key in all_keys:
        pred_val = pred_slots.get(key)
        gold_val = gold_slots.get(key)

        # Handle missing keys
        if gold_val is not None:
            gold_count += 1
        if pred_val is not None:
            pred_count += 1

        if pred_val is None or gold_val is None:
            continue

        key_lower = key.lower()

        # --- token fields (temperature_token / duration_token etc.) ---
        if "token" in key_lower:
            if str(pred_val).strip().lower() == str(gold_val).strip().lower():
                matches += 1.0

        # --- reagent / placeholder slots ---
        elif "reagent" in key_lower or "placeholder" in key_lower:
            if isinstance(pred_val, list) and isinstance(gold_val, list):
                pred_set = Counter([str(x).lower().strip() for x in pred_val])
                gold_set = Counter([str(x).lower().strip() for x in gold_val])
                common = sum((pred_set & gold_set).values())
                if common > 0:
                    matches += common / max(len(pred_val), len(gold_val))
            elif str(pred_val).lower().strip() == str(gold_val).lower().strip():
                matches += 1.0

        # --- numeric-ish slots: *_value / *_unit / amount / time / temp ---
        elif any(
            x in key_lower for x in ["amount", "volume", "mass", "time", "temp", "duration"]
        ):
            try:
                pred_num = float(re.sub(r"[^\d.\-]", "", str(pred_val)) or 0)
                gold_num = float(re.sub(r"[^\d.\-]", "", str(gold_val)) or 0)

                if compare_numeric_with_tolerance(pred_num, gold_num):
                    matches += 1.0

                pred_unit_match = re.search(r"[a-zA-Z°%]+", str(pred_val))
                gold_unit_match = re.search(r"[a-zA-Z°%]+", str(gold_val))

                if pred_unit_match and gold_unit_match:
                    pred_unit = normalize_unit(pred_unit_match.group())
                    gold_unit = normalize_unit(gold_unit_match.group())

                    if pred_unit is None:
                        fatal = True
                    elif gold_unit is not None and pred_unit != gold_unit:
                        matches -= 0.5

            except (ValueError, TypeError):
                pass

        else:
            # Default: exact match
            if str(pred_val).strip().lower() == str(gold_val).strip().lower():
                matches += 1.0

    # Compute F1
    if pred_count == 0 and gold_count == 0:
        return 1.0, fatal
    if pred_count == 0 or gold_count == 0:
        return 0.0, fatal

    precision = max(0.0, matches) / pred_count
    recall = max(0.0, matches) / gold_count

    if precision + recall == 0:
        return 0.0, fatal

    f1 = 2 * precision * recall / (precision + recall)
    return max(0.0, min(1.0, f1)), fatal


# ============================================================================
# Task-specific reward functions
# ============================================================================


def reward_ordering(sample: dict, prediction: dict) -> float:
    """
    Compute reward for ordering task using pairwise accuracy.

    Args:
        sample: Sample dict with ground_truth.correct_order.
        prediction: Prediction dict with predicted_order.

    Returns:
        Reward in [0, 1].
    """
    try:
        truth = sample["ground_truth"]["correct_order"]
        pred_order = prediction.get("predicted_order", [])

        if not truth or not pred_order:
            return 0.0

        # Build position map for truth
        truth_pos = {item: i for i, item in enumerate(truth)}

        # Filter pred to only items in truth, append missing in truth order
        pred_items_in_truth = [x for x in pred_order if x in truth_pos]
        missing = [x for x in truth if x not in pred_items_in_truth]
        pred_seq = pred_items_in_truth + missing

        # Build position map for pred_seq
        pred_pos = {item: i for i, item in enumerate(pred_seq)}

        # Count correctly ordered pairs
        n = len(truth)
        if n < 2:
            return 1.0  # Single element is trivially correct

        correct_pairs = 0
        total_pairs = 0

        for i in range(n):
            for j in range(i + 1, n):
                item_i = truth[i]
                item_j = truth[j]

                # In truth, item_i comes before item_j
                # Check if same in pred_seq
                if pred_pos[item_i] < pred_pos[item_j]:
                    correct_pairs += 1
                total_pairs += 1

        if total_pairs == 0:
            return 1.0

        return correct_pairs / total_pairs

    except Exception as e:
        logger.debug(f"Error in reward_ordering: {e}")
        return 0.0


def reward_contrastive_choice(sample: dict, prediction: dict) -> float:
    """
    Contrastive choice reward: currently simplified to plain 0/1 accuracy.
    Once real probabilities are integrated, it can be restored to a soft reward.

    Args:
        sample: dict with ground_truth.correct_option_idx
        prediction: dict with predicted_option_idx (int)

    Returns:
        Reward in [0, 1].
    """
    try:
        correct_idx = sample["ground_truth"]["correct_option_idx"]
        pred_idx = prediction.get("predicted_option_idx")
        if pred_idx is None:
            return 0.0
        return 1.0 if int(pred_idx) == int(correct_idx) else 0.0
    except Exception as e:
        logger.debug(f"Error in reward_contrastive_choice: {e}")
        return 0.0


def reward_binary_classification(sample: dict, prediction: dict) -> float:
    """
    Current version: does not rely on scores and directly uses label matching to assign a 0/1 reward.

    Args:
        sample: Sample dict with ground_truth.label (bool).
        prediction: Prediction dict with label (bool), score optional.

    Returns:
        Reward in [0, 1].
    """
    try:
        gt_label = bool(sample["ground_truth"]["label"])
        pred_label = prediction.get("label")

        if pred_label is None:
            return 0.0

        pred_label = bool(pred_label)
        return 1.0 if pred_label == gt_label else 0.0

    except Exception as e:
        logger.debug(f"Error in reward_binary_classification: {e}")
        return 0.0


def reward_step_completion(sample: dict, prediction: dict) -> float:
    """
    Compute reward for step completion task.

    Reward = 0.5 * action_em + 0.5 * slot_f1
    - If GT has an action but the predicted action is empty / invalid → 0 points.
    - If all slots are empty, then slot_f1 only gives 1 point when the action is completely correct; otherwise 0.
    """
    try:
        gt_action = sample["ground_truth"].get("action", "")
        gt_slots_raw = sample["ground_truth"].get("slots") or {}

        legend = (
            sample.get("legend")
            or sample.get("meta", {}).get("legend")
            or {}
        )

        gt_slots = canonicalize_slots(gt_slots_raw, legend=legend)

        pred_action = prediction.get("action", "")
        pred_slots_raw = prediction.get("slots") or {}
        pred_slots = canonicalize_slots(pred_slots_raw, legend=legend)

        gt_action_norm = str(gt_action).strip().upper()
        pred_action_norm = str(pred_action).strip().upper()

        if gt_action_norm and (
            not pred_action_norm or pred_action_norm not in ALLOWED_ACTIONS
        ):
            return 0.0

        action_em = 1.0 if gt_action_norm == pred_action_norm else 0.0

        slot_f1, fatal = compute_slot_f1(pred_slots, gt_slots)
        if fatal:
            return 0.0

        if not gt_slots and not pred_slots:
            slot_f1 = 1.0 if action_em == 1.0 else 0.0

        reward = 0.5 * action_em + 0.5 * slot_f1
        return float(max(0.0, min(1.0, reward)))

    except Exception as e:
        logger.debug(f"Error in reward_step_completion: {e}")
        return 0.0


def reward_rationalization(sample: dict, prediction: dict) -> float:
    """
    Softer rationalization reward.

    Design idea:
    - It is still based on token-level matching, but is no longer a "pure F1" metric.
    - Introduce coverage (the proportion of key tokens in the gold answer that are matched), to emphasize coverage of important information.
    - Apply sqrt smoothing to F1 so that small F1 values are not pushed too close to 0.
    - Apply a mild penalty to extremely short outputs, to prevent the model from gaming the score by outputting only one or two words.
    """
    try:
        gold_text = sample["ground_truth"].get("gold_rationale", "") or ""
        pred_text = prediction.get("gold_rationale", "") or ""

        # First tokenize using the existing logic (including stopword removal)
        gold_tokens = tokenize_for_f1(gold_text, remove_stopwords=True)
        pred_tokens = tokenize_for_f1(pred_text, remove_stopwords=True)

        # No output at all -> directly return 0
        if not pred_tokens:
            return 0.0

        # Base F1 (keep your original definition)
        base_f1 = compute_token_f1(pred_tokens, gold_tokens)

        # Coverage: how many unique tokens in gold appear in pred
        gold_set = set(gold_tokens)
        pred_set = set(pred_tokens)
        if gold_set:
            coverage = len(gold_set & pred_set) / len(gold_set)
        else:
            # No gold tokens (theoretically rare) -> treat as full coverage
            coverage = 1.0

        # Smoothed F1: even small F1 values can retain some gradient
        # (e.g., 0.09 -> sqrt -> 0.3)
        smoothed_f1 = base_f1 ** 0.5

        # Core reward composition: coverage emphasizes hitting key information,
        # while F1 reflects phrasing similarity
        reward = 0.5 * coverage + 0.5 * smoothed_f1

        # Length prior: slightly penalize overly short explanations,
        # encouraging complete 2–4 sentence answers
        n_tokens = len(pred_tokens)
        if n_tokens < 5:
            reward *= 0.5  # Very short -> likely overly minimal, so halve the score
        elif n_tokens > 150:
            # Slightly penalize extremely long outputs as well,
            # to discourage excessive verbosity
            reward *= 0.9

        # Clamp to [0,1]
        return float(max(0.0, min(1.0, reward)))

    except Exception as e:
        logger.debug(f"Error in reward_rationalization: {e}")
        return 0.0


# ============================================================================
# Main dispatch for rewards
# ============================================================================


def compute_reward(sample: dict, prediction: dict) -> float:
    """
    Compute reward for a sample based on task type.

    Args:
        sample: Sample dict containing task_type and ground_truth.
        prediction: Prediction dict from parse_model_output.

    Returns:
        Scalar reward in [0, 1].
    """
    task_type = sample.get("task_type", "")

    if task_type == "ordering":
        return reward_ordering(sample, prediction)

    elif task_type == "contrastive_choice":
        return reward_contrastive_choice(sample, prediction)

    elif task_type == "step_validation":
        return reward_binary_classification(sample, prediction)

    elif task_type == "condition_validation":
        return reward_binary_classification(sample, prediction)

    elif task_type == "step_completion":
        return reward_step_completion(sample, prediction)

    elif task_type == "rationalization":
        return reward_rationalization(sample, prediction)

    else:
        logger.warning(f"Unknown task type: {task_type}")
        return 0.0


# ============================================================================
# Parsing helpers (JSON + simple text), GRPO-side post-processing
# ============================================================================

ANSWER_BLOCK_RE = re.compile(
    r"<answer>(.*?)</answer>", re.IGNORECASE | re.DOTALL
)

def _extract_answer_text(output_str: str) -> str:
    """
    Extract the content inside <answer>...</answer> if present.

    If no <answer> block exists, return the original output_str stripped.
    """
    m = ANSWER_BLOCK_RE.search(output_str)
    if m:
        return m.group(1).strip()
    return output_str.strip()

def _safe_json_extract(output_str: str, prefer_action_slots: bool = False) -> Optional[Dict[str, Any]]:
    """
    Try to extract a reasonable JSON object from model output.

    Strategy:
    1) First try the "outer complete JSON": starting from the first '{',
       use brace counting to find the matching '}'.
       - This allows correct parsing of standard JSON with nested slots, such as:
         {"action": "ADD", "slots": { ... }}
    2) If outer parsing fails, fall back to enumerating all "{...}" blocks:
       - Preserve the original logic, but use it as a fallback.
    3) When prefer_action_slots=True (mainly for step_completion):
       - Prefer returning, from back to front, an object that contains both
         "action" and "slots".
       - Otherwise, return the last non-empty dict.
    """
    import json

    if not output_str:
        return None

    text = output_str.strip()
    if not text:
        return None

    candidates: List[Dict[str, Any]] = []

    # ---------- Try parsing the "outer complete JSON" ----------
    first = text.find("{")
    if first != -1:
        depth = 0
        end = -1
        in_str = False
        escape = False

        for i in range(first, len(text)):
            ch = text[i]

            if in_str:
                # Handle strings and escapes in a simple way,
                # so that { } inside strings do not interfere with counting
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        end = i
                        break

        if end > first:
            outer_candidate = text[first : end + 1]
            try:
                obj = json.loads(outer_candidate)
                if isinstance(obj, dict) and obj:
                    candidates.append(obj)
            except json.JSONDecodeError:
                # Outer JSON parsing failed; continue with the fallback path
                pass

    # ---------- Enumerate all non-greedy "{...}" blocks as a fallback ----------
    for m in re.finditer(r"\{.*?\}", text, re.DOTALL):
        block = m.group()
        try:
            obj = json.loads(block)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and obj:
            candidates.append(obj)

    if not candidates:
        return None

    # ---------- Select the most appropriate object based on the need ----------
    if prefer_action_slots:
        # Search from back to front for an object containing both
        # "action" and "slots" (for step_completion)
        for obj in reversed(candidates):
            if isinstance(obj, dict) and "action" in obj and "slots" in obj:
                return obj

    # By default, return the last non-empty dict
    return candidates[-1]

def _get_truth_order(sample: dict) -> List[str]:
    """Helper: truth ordering as list of strings."""
    truth = sample.get("ground_truth", {}).get("correct_order") or []
    return [str(x) for x in truth]


def _clean_ordering_sequence(sample: dict, got: List[Any]) -> List[str]:
    truth = _get_truth_order(sample)
    if not truth:
        return [str(x) for x in got]

    truth_set = set(truth)
    seen: set[str] = set()
    clean: List[str] = []

    # First collect the ids in the prediction that actually appear in truth
    for x in got:
        s = str(x).strip()
        if s in truth_set and s not in seen:
            clean.append(s)
            seen.add(s)

    # Key change: if no valid id is found at all, treat it as "no answer produced"
    # and let the upstream reward function return 0
    if not clean:
        return []

    # Only when part of the ids have already been matched,
    # append the remaining truth ids to the end
    for t in truth:
        if t not in seen:
            clean.append(t)

    return clean


def _extract_ids_from_text(sample: dict, output_str: str) -> List[str]:
    """
    From raw text like 'Answer: 0, 1, 2\\n[1.5ex]0.2.2.1...' extract candidate step_ids
    based on ground_truth.correct_order (assumed numeric ids).
    """
    truth = _get_truth_order(sample)
    truth_set = set(truth)
    if not truth:
        return []

    ids: List[str] = []
    for m in re.finditer(r"\d+", output_str):
        v = m.group(0)
        if v in truth_set:
            ids.append(v)
    return ids


def _get_options(sample: dict) -> List[Any]:
    """Try to pull options list from sample in various likely places."""
    if isinstance(sample.get("options"), list):
        return sample["options"]
    meta = sample.get("meta") or {}
    if isinstance(meta.get("options"), list):
        return meta["options"]
    gt = sample.get("ground_truth") or {}
    if isinstance(gt.get("options"), list):
        return gt["options"]
    return []


def _normalize_contrastive_prediction(
    sample: dict,
    obj: Dict[str, Any],
    output_str: str,
) -> Dict[str, Any]:
    """
    Normalize contrastive_choice prediction similar to post_contrastive:

    - Ensure idx is a valid int in [0, len(options)-1].
    - If possible, align predicted_choice with options list.
    - Normalize probs to be a probability vector aligned with options.
    """
    opts = _get_options(sample)
    n_opts = len(opts)

    choice = obj.get("predicted_choice") or obj.get("choice")
    pred_idx = obj.get("predicted_option_idx", obj.get("pred_idx"))
    probs = obj.get("probs", obj.get("probabilities"))
    answer = obj.get("answer")

    # Try to parse an integer / letter index from "answer" if idx is missing
    if pred_idx is None and answer is not None:
        ans = str(answer).strip().upper()
        m = re.search(r"\b(\d+|[A-Z])\b", ans)
        if m:
            val = m.group(1)
            if val.isdigit():
                pred_idx = int(val)
            else:
                pred_idx = ord(val) - ord("A")

    # If still no idx, try to parse from the full text (like simple_format)
    if pred_idx is None:
        text_upper = output_str.upper()
        prefer_match = re.search(
            r"(FINAL ANSWER|FINAL CHOICE|ANSWER)\s*[:=]?\s*(\d+|[A-Z])", text_upper
        )
        if prefer_match:
            val = prefer_match.group(2)
        else:
            m = re.search(r"\b(\d+|[A-Z])\b", text_upper)
            val = m.group(1) if m else None

        if val is not None:
            if val.isdigit():
                pred_idx = int(val)
            else:
                pred_idx = ord(val) - ord("A")

    # Coerce idx to int and clamp into range
    if isinstance(pred_idx, str):
        try:
            pred_idx = int(pred_idx)
        except ValueError:
            if len(pred_idx) == 1 and "A" <= pred_idx.upper() <= "Z":
                pred_idx = ord(pred_idx.upper()) - ord("A")
            else:
                pred_idx = None

    if not isinstance(pred_idx, int):
        pred_idx = 0
    if n_opts > 0:
        if pred_idx < 0 or pred_idx >= n_opts:
            pred_idx = max(0, min(pred_idx, n_opts - 1))
    else:
        pred_idx = 0  # degenerate case, will be ignored anyway

    # Try to align predicted_choice with options when available
    if not choice and n_opts > 0:
        # If choice missing, try to map idx→choice
        choice = opts[pred_idx]
    elif choice and n_opts > 0 and choice not in opts:
        # Try to find which option is mentioned in raw output
        text = output_str
        matched = None
        for i, o in enumerate(opts):
            if isinstance(o, str) and o in text:
                matched = i
                break
        if matched is not None:
            pred_idx = matched
            choice = opts[pred_idx]
        else:
            # Fallback: pick first option to keep it legal
            pred_idx = 0
            choice = opts[0]

    # Normalize probs (length & sum to 1)
    if isinstance(probs, list) and n_opts > 0 and len(probs) == n_opts:
        fixed: List[float] = []
        for p in probs:
            try:
                v = float(p)
                if not (v == v):  # NaN
                    v = 0.0
                if v < 0:
                    v = 0.0
                fixed.append(v)
            except Exception:
                fixed.append(0.0)
        s = sum(fixed)
        if s <= 0:
            probs = [0.0] * n_opts
            probs[pred_idx] = 1.0
        else:
            probs = [v / s for v in fixed]
    else:
        if n_opts > 0:
            probs = [0.0] * n_opts
            probs[pred_idx] = 1.0
        else:
            probs = []

    return {
        "predicted_choice": choice if n_opts > 0 else "",
        "predicted_option_idx": int(pred_idx),
        "probs": probs,
    }


# ============================================================================
# Parsing: JSON-first, then simple text
# ============================================================================

def parse_model_output_json_format(sample: dict, output_str: str) -> dict:
    """
    JSON-first parser assuming the model outputs a JSON object.

    Aligned with the post_* behavior of the offline prediction script:
    - ordering: clean the sequence using ground_truth.correct_order
    - contrastive_choice: normalize idx / choice / probs using options
    - step_validation / condition_validation: output label + score in [0,1]
    - step_completion: normalize action + canonicalize_slots
    - rationalization: gold_rationale text
    """
    task_type = sample.get("task_type", "")

    # First look only at the content inside <answer>, to avoid interference
    # from <thought> and example JSON
    core = _extract_answer_text(output_str)

    # Enable prefer_action_slots for step_completion, so it preferentially
    # picks {"action": "...", "slots": {...}}
    parsed = _safe_json_extract(
        core,
        prefer_action_slots=(task_type == "step_completion"),
    )
    if parsed is None:
        # No trustworthy JSON found; let simple_format handle it
        return {}

    if task_type == "ordering":
        order = parsed.get("order", parsed.get("predicted_order"))
        if order is None:
            return {}
        if isinstance(order, str):
            order = [x.strip() for x in re.split(r"[,\n]+", order) if x.strip()]
        if not isinstance(order, list):
            return {}
        clean = _clean_ordering_sequence(sample, order)
        return {"predicted_order": clean}

    elif task_type == "contrastive_choice":
        obj = dict(parsed)
        normalized = _normalize_contrastive_prediction(sample, obj, core)
        return normalized

    elif task_type in ("step_validation", "condition_validation"):
        # Only accept explicit valid / label fields
        label = parsed.get("valid", parsed.get("label"))
        score = parsed.get("confidence", parsed.get("score"))

        # Parse label (bool/string -> bool)
        if isinstance(label, str):
            label_lower = label.lower().strip()
            if label_lower in ("true", "yes", "1", "valid"):
                label = True
            elif label_lower in ("false", "no", "0", "invalid"):
                label = False
            else:
                label = None

        # If there is no explicit label, treat this JSON output as invalid
        # -> let simple_format handle it, or directly assign 0 reward
        if label is None:
            return {}

        # score is only auxiliary information; clamp it if present,
        # otherwise assign a default
        try:
            s = float(score) if score is not None else 0.9 if label else 0.1
        except (TypeError, ValueError):
            s = 0.9 if label else 0.1
        s = max(0.0, min(1.0, s))

        return {"label": bool(label), "score": s}


    elif task_type == "step_completion":
        action = ""
        slots: Dict[str, Any] = {}

        # If the JSON itself already contains "action" + "slots",
        # prefer using it first (aligned with the current template)
        if isinstance(parsed, dict) and "action" in parsed and "slots" in parsed:
            action = str(parsed.get("action", "")).strip().upper()
            raw_slots = parsed.get("slots") or {}
            if isinstance(raw_slots, dict):
                slots = raw_slots
            else:
                # Fallback: try to convert complex structures into a dict
                try:
                    import json
                    tmp = json.loads(json.dumps(raw_slots))
                    if isinstance(tmp, dict):
                        slots = tmp
                except Exception:
                    slots = {}
            return {"action": action, "slots": slots}

        # Otherwise fall back to the old "Action: XXX" / "Slots: { ... }"
        # format (search inside the answer text)
        all_actions = re.findall(
            r"Action[:\s]+([A-Z]+)", core, re.IGNORECASE
        )
        for cand in reversed(all_actions):
            cand_up = cand.strip().upper()
            if cand_up in ALLOWED_ACTIONS:
                action = cand_up
                break

        slots_matches = re.findall(
            r"Slots[:\s]+(\{.*?\})", core, re.IGNORECASE | re.DOTALL
        )
        if slots_matches:
            last_slots_str = slots_matches[-1]
            try:
                import json
                parsed_slots = json.loads(last_slots_str)
                if isinstance(parsed_slots, dict):
                    slots = parsed_slots
            except json.JSONDecodeError:
                pass

        return {"action": action, "slots": slots}

    elif task_type == "rationalization":
        rat = (
            parsed.get("gold_rationale")
            or parsed.get("rationale")
            or parsed.get("predicted_rationale")
            or parsed.get("explanation")
        )
        if not rat:
            return {}
        return {"gold_rationale": str(rat).strip()}

    # Unknown task type, or no useful fields could be parsed
    return {}


def parse_model_output_simple_format(sample: dict, output_str: str) -> dict:
    """
    Fallback parser for plain-text outputs.

    Assumes:
    - ordering: extract numeric ids from the text, then filter/complete using truth.
    - contrastive_choice: numbers/letters in the text -> idx.
    - binary: YES/NO-like output -> label + score.
    - step_completion: "ACTION: X" + optional "SLOTS: {...}" JSON.
    - rationalization: treat the entire text as the rationale.
    """
    task_type = sample.get("task_type", "")

    # Only look at the content inside <answer>, to avoid interference from <thought>
    output_str = _extract_answer_text(output_str)

    if task_type == "ordering":
        # Prefer extracting numeric sequences from the full text based on truth ids
        ids = _extract_ids_from_text(sample, output_str)
        if not ids:
            # Fallback: old comma/newline split
            items = re.split(r"[,\n]+", output_str)
            items = [x.strip() for x in items if x.strip()]
            ids = items
        clean = _clean_ordering_sequence(sample, ids)
        return {"predicted_order": clean}

    elif task_type == "contrastive_choice":
        # Roughly share the same normalization logic as the JSON branch:
        obj: Dict[str, Any] = {}
        text_upper = output_str.upper()
        prefer_match = re.search(
            r"(FINAL ANSWER|FINAL CHOICE|ANSWER)\s*[:=]?\s*(\d+|[A-Z])", text_upper
        )
        if prefer_match:
            val = prefer_match.group(2)
        else:
            m = re.search(r"\b(\d+|[A-Z])\b", text_upper)
            val = m.group(1) if m else None

        if val is not None:
            obj["answer"] = val

        normalized = _normalize_contrastive_prediction(sample, obj, output_str)
        return normalized

    elif task_type in ("step_validation", "condition_validation"):
        # Only accept the canonical formats:
        # 1) "ANSWER: YES/NO"
        # 2) The first non-empty line is YES or NO
        text = output_str.strip()
        text_upper = text.upper()

        label = None
        score = 0.5  # This is only a placeholder; it is used only if matching succeeds

        # -------- First try parsing the explicit format "ANSWER: YES/NO" --------
        m = re.search(r"\bANSWER\s*[:=]\s*(YES|NO)\b", text_upper)

        # -------- If there is no ANSWER:, check the first non-empty line --------
        if not m:
            for line in text_upper.splitlines():
                line = line.strip()
                if not line:
                    continue  # Skip empty lines
                m = re.match(r"^(YES|NO)\b", line)
                break  # Only inspect the first non-empty line

        # If YES/NO is still not matched, treat the output as not following the template
        # -> do not assign a label
        if not m:
            # Return an empty dict so the upstream reward_binary_classification
            # sees label=None -> reward=0
            return {}

        # Only treat it as a valid prediction if there is an explicit YES/NO
        ans = m.group(1)
        if ans == "YES":
            label = True
            score = 0.9
        else:
            label = False
            score = 0.1

        return {"label": label, "score": score}


    elif task_type == "step_completion":
        action = ""
        slots: Dict[str, Any] = {}

        # Find all "Action: XXX"
        all_actions = re.findall(r"ACTION[:\s]+([A-Z]+)", output_str, re.IGNORECASE)
        if all_actions:
            action = all_actions[-1].strip().upper()

        # Find all JSON objects inside "Slots: { ... }" and take the last one
        slots_matches = re.findall(
            r"SLOTS[:\s]+(\{.*?\})", output_str, re.IGNORECASE | re.DOTALL
        )
        if slots_matches:
            last_slots_str = slots_matches[-1]
            try:
                import json

                parsed_slots = json.loads(last_slots_str)
                if isinstance(parsed_slots, dict):
                    slots = parsed_slots
            except json.JSONDecodeError:
                # If JSON parsing fails, keep slots empty
                pass

        return {"action": action, "slots": slots}

    elif task_type == "rationalization":
        # Directly treat the <answer> content as the rationale
        return {"gold_rationale": output_str}

    return {}


def parse_model_output(sample: dict, output_str: str) -> dict:
    """
    Default parser used by GRPO / compute_reward.

    Strategy:
    - First try the JSON format (parse_model_output_json_format)
    - If it returns an empty dict or raises an exception, fall back to simple_format
      (parse_model_output_simple_format)

    The returned prediction structure is aligned with the post_* format
    used by the evaluation scripts:

    - ordering: {"predicted_order": List[str]}
    - contrastive_choice: {"predicted_option_idx": int, "probs": List[float], "predicted_choice": str}
    - step_validation/condition_validation: {"label": bool, "score": float}
    - step_completion: {"action": str, "slots": dict (canonicalized)}
    - rationalization: {"gold_rationale": str}
    """
    task_type = sample.get("task_type", "")

    # First try the JSON format
    try:
        parsed = parse_model_output_json_format(sample, output_str)
        if parsed:
            return parsed
    except Exception as e:
        logger.debug(
            f"parse_model_output_json_format error for task {task_type}: {e}"
        )

    # Fall back to simple text parsing
    try:
        return parse_model_output_simple_format(sample, output_str)
    except Exception as e:
        logger.debug(f"parse_model_output_simple_format error for task {task_type}: {e}")
        return {}


# ============================================================================
# Basic sanity tests (optional)
# ============================================================================

if __name__ == "__main__":
    # Test ordering reward
    sample = {
        "task_type": "ordering",
        "ground_truth": {"correct_order": ["A", "B", "C", "D"]},
    }
    pred = {"predicted_order": ["A", "C", "B", "D"]}
    r = compute_reward(sample, pred)
    print(f"Ordering reward (should be < 1): {r:.4f}")

    # Test contrastive choice reward (0/1 accuracy)
    sample = {
        "task_type": "contrastive_choice",
        "ground_truth": {"correct_option_idx": 2},
        "options": ["opt0", "opt1", "opt2", "opt3"],
    }
    pred = {"predicted_option_idx": 2, "probs": [0.1, 0.1, 0.7, 0.1]}
    r = compute_reward(sample, pred)
    print(f"Contrastive choice reward (should be 1.0): {r:.4f}")

    # Test binary classification reward (0/1)
    sample = {"task_type": "step_validation", "ground_truth": {"label": True}}
    pred = {"label": True, "score": 0.9}
    r = compute_reward(sample, pred)
    print(f"Binary classification reward (should be 1.0): {r:.4f}")

    # Test step completion reward
    sample = {
        "task_type": "step_completion",
        "ground_truth": {
            "action": "ADD",
            "slots": {"reagent": "NaOH", "amount": "10 mL"},
        },
        "legend": {"$1$": "NaOH"},
    }
    pred = {
        "action": "ADD",
        "slots": {"reagent": "NaOH", "amount": "10 ml"},
    }
    r = compute_reward(sample, pred)
    print(f"Step completion reward (should be high / 1.0): {r:.4f}")

    # Test rationalization reward
    sample = {
        "task_type": "rationalization",
        "ground_truth": {
            "gold_rationale": "The reaction requires heating to increase the rate."
        },
    }
    pred = {"gold_rationale": "Heating is required to increase the reaction rate."}
    r = compute_reward(sample, pred)
    print(f"Rationalization reward (should be high): {r:.4f}")
