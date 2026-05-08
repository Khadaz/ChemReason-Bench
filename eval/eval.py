#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ChemReason-Bench evaluator (v2, split by benchmark_id ranges)

Added on top of v1:
- Evaluation results divided into three parts:
  * range_1_400  : Only count samples with benchmark_id in [1, 400]
  * range_401_500: Only count samples with benchmark_id in [401, 500]
  * overall      : Count all samples (consistent with original v1 behavior)
"""

from __future__ import annotations
import argparse
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple, Optional
from bert_score import score as bertscore

import yaml

# ----------------------------- I/O -----------------------------

def parse_benchmark_id_from_task_id(tid: str) -> Optional[int]:
    """
    Parse the benchmark id in the middle of task_id.
    Assumed format: <task_type>_<benchmark_id>_<idx>
    Example: step_validation_500_1 -> 500
    """
    parts = tid.split("_")
    # Standard format: XXX_number_number
    if len(parts) >= 3 and parts[1].isdigit():
        return int(parts[1])

    # Fallback: use regex to find the middle number
    m = re.search(r"_(\d+)_\d+$", tid)
    if m:
        return int(m.group(1))

    return None

def read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, 'r', encoding='utf-8') as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            rows.append(json.loads(ln))
    return rows

# --------------------------- Utilities -------------------------

def safe_div(a: float, b: float) -> float:
    return a / b if b else 0.0

# Kendall tau helpers

def kendall_tau_norm(pred: List[str], truth: List[str]) -> float:
    truth_pos = {k: i for i, k in enumerate(truth)}
    pred_seq = [p for p in pred if p in truth_pos]

    if len(pred_seq) < 2:
        return 0.0

    n = len(pred_seq)
    concordant = 0
    discordant = 0
    for i in range(n):
        for j in range(i + 1, n):
            pi, pj = pred_seq[i], pred_seq[j]
            if truth_pos[pi] < truth_pos[pj]:
                concordant += 1
            else:
                discordant += 1
    total = concordant + discordant
    if total == 0:
        return 0.0
    tau = (concordant - discordant) / total
    return (tau + 1.0) / 2.0


def pairwise_accuracy(pred: List[str], truth: List[str]) -> float:
    """
    More conservative definition:
    - Only look at legal step_ids in pred that appear in truth;
    - Do pairwise comparison on the ordering of these legal step_ids;
    - If fewer than 2 legal ids, consider completely failed → 0 points;
    - No longer use ground truth to "fill in" missing steps.
    """
    # Map each step_id in truth to its true position
    truth_pos = {k: i for i, k in enumerate(truth)}

    # Only keep legal ids that appear in truth, and retain in the order given by the model
    pred_seq = [p for p in pred if p in truth_pos]

    # If no legal ids, means model gave no usable order → 0 points
    if len(pred_seq) < 2:
        return 0.0

    n = len(pred_seq)
    total_pairs = n * (n - 1) // 2
    if total_pairs == 0:
        return 0.0

    correct = 0
    for i in range(n):
        for j in range(i + 1, n):
            pi = pred_seq[i]
            pj = pred_seq[j]
            if truth_pos[pi] < truth_pos[pj]:
                correct += 1

    return safe_div(correct, total_pairs)


# ROC/PR helpers (no sklearn)

def auc_xy(xs: List[float], ys: List[float]) -> float:
    # xs increasing; trapezoid
    area = 0.0
    for i in range(1, len(xs)):
        dx = xs[i] - xs[i - 1]
        area += dx * (ys[i] + ys[i - 1]) * 0.5
    return area


def compute_auroc(scores: List[float], labels: List[int]) -> Optional[float]:
    pos = sum(labels)
    neg = len(labels) - pos
    if pos == 0 or neg == 0:
        return None

    n = len(scores)
    # Sort scores in ascending order, calculate average rank with ties
    order = sorted(range(n), key=lambda i: scores[i])
    ranks = [0.0] * n
    i = 0
    cur_rank = 1.0
    while i < n:
        j = i + 1
        while j < n and scores[order[j]] == scores[order[i]]:
            j += 1
        # Average rank for tied segment [i, j)
        avg_rank = (2 * cur_rank + (j - i) - 1) / 2.0
        for k in range(i, j):
            ranks[order[k]] = avg_rank
        cur_rank += (j - i)
        i = j

    sum_pos_ranks = sum(r for r, y in zip(ranks, labels) if y == 1)
    # Classic formula: U / (pos * neg)
    return (sum_pos_ranks - pos * (pos + 1) / 2.0) / (pos * neg)


def compute_auprc(scores: List[float], labels: List[int]) -> Optional[float]:
    pos = sum(labels)
    if pos == 0:
        return None
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    tp = 0
    fp = 0
    prec = []
    rec = []
    for i in order:
        if labels[i] == 1:
            tp += 1
        else:
            fp += 1
        prec.append(safe_div(tp, tp + fp))
        rec.append(safe_div(tp, pos))
    # prepend (0,1) for proper curve ends
    rec = [0.0] + rec
    prec = [prec[0]] + prec  # precision at recall 0 defined as first precision
    return auc_xy(rec, prec)

# ECE (binary and multiclass top-label)

def ece_binary(scores: List[float], labels: List[int], bins: int = 10) -> float:
    if not scores:
        return 0.0
    bin_tot = [0] * bins
    bin_pos = [0] * bins
    bin_conf = [0.0] * bins
    for s, y in zip(scores, labels):
        b = min(bins - 1, int(s * bins))
        bin_tot[b] += 1
        bin_pos[b] += int(y == 1)
        bin_conf[b] += s
    ece = 0.0
    n = len(scores)
    for b in range(bins):
        if bin_tot[b] == 0:
            continue
        acc = bin_pos[b] / bin_tot[b]
        conf = bin_conf[b] / bin_tot[b]
        ece += (bin_tot[b] / n) * abs(acc - conf)
    return ece


def ece_multiclass_toplabel(probs: List[List[float]], y: List[int], bins: int = 10) -> float:
    if not probs:
        return 0.0
    n = len(probs)
    maxp = []
    hits = []
    for i, p in enumerate(probs):
        if not p:
            maxp.append(0.0)
            hits.append(0)
            continue
        k = max(range(len(p)), key=lambda j: p[j])
        maxp.append(p[k])
        hits.append(1 if k == y[i] else 0)
    bin_tot = [0] * bins
    bin_hit = [0] * bins
    bin_conf = [0.0] * bins
    for m, h in zip(maxp, hits):
        b = min(bins - 1, int(m * bins))
        bin_tot[b] += 1
        bin_hit[b] += h
        bin_conf[b] += m
    ece = 0.0
    for b in range(bins):
        if bin_tot[b] == 0:
            continue
        acc = bin_hit[b] / bin_tot[b]
        conf = bin_conf[b] / bin_tot[b]
        ece += (bin_tot[b] / n) * abs(acc - conf)
    return ece

# --------------------- Tokenization (rationalization) ---------------------

_PUNCT_RE = re.compile(r"[\.,;:!\?\(\)\[\]\{\}\-\/_`'\"\^\|]")
_WS_RE = re.compile(r"\s+")

EN_STOP = {
    # minimal English stop list
    'a','an','the','and','or','but','if','is','are','was','were','be','been','am','to','of','in','on','for','by','with','as','at','from','that','this','these','those','it','its','their','which','who','whom','than','then','so','such','not','no','yes','can','could','should','would','may','might','will','shall','do','does','did','have','has','had','we','you','they','he','she','i','me','my','your','our','us'
}

def normalize_text(s: str, lower: bool = True, strip_punct: bool = True) -> str:
    if s is None:
        return ""
    if lower:
        s = s.lower()
    if strip_punct:
        s = _PUNCT_RE.sub(" ", s)
    s = _WS_RE.sub(" ", s).strip()
    return s


def tokenize_en(s: str, stopwords: Optional[set] = None) -> List[str]:
    s = normalize_text(s)
    toks = [t for t in s.split() if t]
    if stopwords:
        toks = [t for t in toks if t not in stopwords]
    return toks


def token_f1(pred: str, truth: str, stopwords: set) -> float:
    pt = tokenize_en(pred, stopwords)
    gt = tokenize_en(truth, stopwords)
    if not pt and not gt:
        return 1.0
    if not pt or not gt:
        return 0.0
    pc = Counter(pt)
    gc = Counter(gt)
    overlap = sum((pc & gc).values())
    prec = safe_div(overlap, sum(pc.values()))
    rec = safe_div(overlap, sum(gc.values()))
    if prec + rec == 0:
        return 0.0
    return 2 * prec * rec / (prec + rec)

def lcs_len(x: List[str], y: List[str]) -> int:
    """Length of Longest Common Subsequence between token lists x, y."""
    m, n = len(x), len(y)
    if m == 0 or n == 0:
        return 0
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        xi = x[i - 1]
        for j in range(1, n + 1):
            if xi == y[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = dp[i - 1][j] if dp[i - 1][j] >= dp[i][j - 1] else dp[i][j - 1]
    return dp[m][n]


def rouge_l_f1(pred: str, truth: str) -> float:
    """ROUGE-L F1 (simple implementation based on LCS)."""
    pred_toks = tokenize_en(pred, stopwords=None)
    truth_toks = tokenize_en(truth, stopwords=None)
    if not pred_toks and not truth_toks:
        return 1.0
    if not pred_toks or not truth_toks:
        return 0.0
    L = lcs_len(pred_toks, truth_toks)
    prec = safe_div(L, len(pred_toks))
    rec = safe_div(L, len(truth_toks))
    if prec + rec == 0:
        return 0.0
    return 2 * prec * rec / (prec + rec)


def bleu_score(pred: str, truth: str, max_n: int = 4, smooth_eps: float = 1e-9) -> float:
    """
    Simplified BLEU: n-gram precision + brevity penalty, single reference.
    On short texts like rationalization, it's more of a reference metric.
    """
    pred_toks = tokenize_en(pred, stopwords=None)
    truth_toks = tokenize_en(truth, stopwords=None)
    if not pred_toks or not truth_toks:
        return 0.0

    precisions: List[float] = []
    for n in range(1, max_n + 1):
        if len(pred_toks) < n:
            precisions.append(smooth_eps)
            continue
        pred_ngrams = Counter(tuple(pred_toks[i:i+n]) for i in range(len(pred_toks) - n + 1))
        truth_ngrams = Counter(tuple(truth_toks[i:i+n]) for i in range(len(truth_toks) - n + 1))
        overlap = sum((pred_ngrams & truth_ngrams).values())
        total = max(sum(pred_ngrams.values()), 1)
        precisions.append((overlap + smooth_eps) / (total + smooth_eps))

    # geometric mean of precisions
    geo_mean = math.exp(sum(math.log(p) for p in precisions) / max_n)

    # brevity penalty
    len_p = len(pred_toks)
    len_r = len(truth_toks)
    if len_p > len_r:
        bp = 1.0
    else:
        bp = math.exp(1.0 - safe_div(len_r, len_p)) if len_p > 0 else 0.0

    return bp * geo_mean

# --------------------- Step completion comparison ---------------------

DEFAULT_UCUM = {
    # volume
    'μl':'uL','µl':'uL','ul':'uL','μL':'uL','µL':'uL','uL':'uL','ml':'mL','mL':'mL','l':'L','L':'L',
    # mass
    'mg':'mg','g':'g','kg':'kg','µg':'ug','μg':'ug','ug':'ug','ng':'ng',
    # substance amount
    'mol':'mol','mmol':'mmol','µmol':'umol','μmol':'umol','umol':'umol',
    # time
    's':'s','sec':'s','secs':'s','second':'s','seconds':'s','min':'min','mins':'min','minute':'min','minutes':'min','h':'h','hr':'h','hour':'h','hours':'h',
    # temperature
    '°c':'C','c':'C','°f':'F','f':'F','k':'K','C':'C','F':'F','K':'K',
}

TIME_UNITS = {'s','min','h'}
TEMP_UNITS = {'C','F','K'}

@dataclass
class UnitPolicy:
    abs_tol_temp: float = 1.0
    rel_tol_amount: float = 0.05
    rel_tol_time: float = 0.10


def load_ucum_map(path: Optional[str]) -> Dict[str, str]:
    if not path:
        return DEFAULT_UCUM.copy()
    try:
        data = yaml.safe_load(open(path, 'r', encoding='utf-8'))
        # flatten simple key: value map
        if isinstance(data, dict):
            m = DEFAULT_UCUM.copy()
            for k, v in data.items():
                if isinstance(k, str) and isinstance(v, str):
                    m[k] = v
            return m
    except Exception:
        pass
    return DEFAULT_UCUM.copy()


def norm_unit(u: Any, ucum: Dict[str, str]) -> Any:
    if not isinstance(u, str):
        return u
    key = u.strip()
    low = key.lower()
    return ucum.get(low, key)


def units_legal(unit: Optional[str]) -> bool:
    if unit is None:
        return False
    u = str(unit)
    if u in TIME_UNITS or u in TEMP_UNITS:
        return True
    # Accept the common mass/volume/mole units from DEFAULT_UCUM as legal
    if u in {'mg','g','kg','ug','ng','uL','mL','L','mol','mmol','umol'}:
        return True
    return False


def compare_numeric_slot(kind: str, pred_val: Any, pred_unit: Any, gt_val: Any, gt_unit: Any, policy: UnitPolicy) -> bool:
    # Units must match exactly after normalization
    if pred_unit is None or gt_unit is None or str(pred_unit) != str(gt_unit):
        return False
    try:
        pv = float(pred_val)
        gv = float(gt_val)
    except Exception:
        return False
    if kind == 'temperature':
        return abs(pv - gv) <= policy.abs_tol_temp
    elif kind == 'time':
        denom = abs(gv) if gv != 0 else 1.0
        return abs(pv - gv) <= policy.rel_tol_time * denom
    elif kind == 'amount':
        denom = abs(gv) if gv != 0 else 1.0
        return abs(pv - gv) <= policy.rel_tol_amount * denom
    return False


def slot_f1(pred_slots: Dict[str, Any], gt_slots: Dict[str, Any], ucum: Dict[str, str], policy: UnitPolicy) -> Tuple[float, bool]:
    """Returns (slot_f1, fatal_error_flag).
    We treat:
      * reagents as an unordered multiset of placeholders (values that look like $123$)
      * amount/time/temperature as grouped attributes requiring both value+unit with tolerances
      * *_token fields require exact string match
    Fatal error if any unit present is illegal.
    """
    # Normalize units in copies
    pred = dict(pred_slots or {})
    gt = dict(gt_slots or {})

    # Normalize units
    for k in list(pred.keys()):
        if k.endswith('_unit'):
            pred[k] = norm_unit(pred[k], ucum)
    for k in list(gt.keys()):
        if k.endswith('_unit'):
            gt[k] = norm_unit(gt[k], ucum)

    fatal = False
    # Illegal unit check
    for k, v in list(pred.items()):
        if k.endswith('_unit') and v is not None and not units_legal(v):
            fatal = True
    
    # Extract reagent values
    def reagent_values(d: Dict[str, Any]) -> List[str]:
        vals = []
        for k, v in d.items():
            if k == 'reagent' or k.startswith('reagent_'):
                if isinstance(v, str):
                    vals.append(v.strip())
        return vals

    pred_reags = reagent_values(pred)
    gt_reags = reagent_values(gt)

    # Other atomic slot groups (at most one per sample)
    groups = [
        ('amount', 'amount_value', 'amount_unit'),
        ('time', 'duration_value', 'duration_unit'),
        ('temperature', 'temperature_value', 'temperature_unit'),
    ]

    # Token fields exact match
    token_fields = ['duration_token', 'temperature_token']

    TP = 0
    FP = 0
    FN = 0

    # Reagent multiset matching
    if gt_reags or pred_reags:
        pc = Counter(pred_reags)
        gc = Counter(gt_reags)
        match = sum((pc & gc).values())
        TP += match
        FP += max(0, sum(pc.values()) - match)
        FN += max(0, sum(gc.values()) - match)

    # Grouped numeric slots
    for kind, v_key, u_key in groups:
        gt_has = (v_key in gt) or (u_key in gt)
        pr_has = (v_key in pred) or (u_key in pred)
        if not gt_has and not pr_has:
            continue
        if gt_has and pr_has and compare_numeric_slot(kind, pred.get(v_key), pred.get(u_key), gt.get(v_key), gt.get(u_key), policy):
            TP += 1
        else:
            if pr_has:
                FP += 1
            if gt_has:
                FN += 1

    # Token exact match
    for tkey in token_fields:
        gt_has = tkey in gt
        pr_has = tkey in pred
        if not gt_has and not pr_has:
            continue
        if gt_has and pr_has and str(pred[tkey]) == str(gt[tkey]):
            TP += 1
        else:
            if pr_has:
                FP += 1
            if gt_has:
                FN += 1

    prec = safe_div(TP, TP + FP)
    rec = safe_div(TP, TP + FN)
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return f1, fatal

# ------------------------- Task evaluators -------------------------

def eval_ordering(pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]]) -> Dict[str, float]:
    accs = []
    ems = []
    taus = []
    for pr, gt in pairs:
        pred_order = pr['prediction'].get('predicted_order') or pr['prediction'].get('order') or []
        truth = gt['ground_truth']['correct_order']
        accs.append(pairwise_accuracy(pred_order, truth))
        ems.append(1.0 if list(map(str, pred_order)) == list(map(str, truth)) else 0.0)
        taus.append(kendall_tau_norm(list(map(str, pred_order)), list(map(str, truth))))
    return {
        'pairwise_accuracy': sum(accs) / len(accs) if accs else 0.0,
        'exact_match': sum(ems) / len(ems) if ems else 0.0,
        'kendall_tau_norm': sum(taus) / len(taus) if taus else 0.0,
    }


def eval_contrastive(pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]], ece_bins: int = 10) -> Dict[str, float]:
    top1 = []
    losses = []
    mrrs = []
    all_probs = []
    all_gold = []
    for pr, gt in pairs:
        pred = pr['prediction']
        probs = pred.get('probs') or []
        pred_idx = pred.get('predicted_option_idx', 0)
        gold_idx = gt['ground_truth']['correct_option_idx']
        # top1
        top1.append(1.0 if int(pred_idx) == int(gold_idx) else 0.0)
        # log loss
        eps = 1e-15
        p = probs[gold_idx] if (isinstance(probs, list) and len(probs) > gold_idx) else 0.0
        p = min(max(float(p), eps), 1 - eps)
        losses.append(-math.log(p))
        # mrr
        if isinstance(probs, list) and probs:
            ranked = sorted(range(len(probs)), key=lambda i: -probs[i])
            rank = ranked.index(gold_idx) + 1
            mrrs.append(1.0 / rank)
        else:
            mrrs.append(1.0 if pred_idx == gold_idx else 0.0)
        all_probs.append(list(map(float, probs)) if isinstance(probs, list) else [])
        all_gold.append(int(gold_idx))
    ece = ece_multiclass_toplabel(all_probs, all_gold, bins=ece_bins) if all_probs else 0.0
    return {
        'top1_accuracy': sum(top1) / len(top1) if top1 else 0.0,
        'log_loss': sum(losses) / len(losses) if losses else 0.0,
        'mrr': sum(mrrs) / len(mrrs) if mrrs else 0.0,
        'ece': ece,
    }


def eval_binary(pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]], ece_bins: int = 10) -> Dict[str, Optional[float]]:
    ys = []
    yhat = []
    yprob = []
    for pr, gt in pairs:
        pred = pr['prediction']
        ys.append(1 if bool(gt['ground_truth']['label']) else 0)
        yhat.append(1 if bool(pred.get('label')) else 0)
        s = pred.get('score')
        try:
            yprob.append(float(s))
        except Exception:
            yprob.append(0.5)
    # metrics
    tp = sum(1 for yy, hh in zip(ys, yhat) if yy == 1 and hh == 1)
    fp = sum(1 for yy, hh in zip(ys, yhat) if yy == 0 and hh == 1)
    fn = sum(1 for yy, hh in zip(ys, yhat) if yy == 1 and hh == 0)
    prec = safe_div(tp, tp + fp)
    rec = safe_div(tp, tp + fn)
    f1_pos = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    acc = sum(1 for yy, hh in zip(ys, yhat) if yy == hh)
    acc = safe_div(acc, len(ys)) if ys else 0.0
    brier = sum((p - y) ** 2 for p, y in zip(yprob, ys)) / len(ys) if ys else 0.0
    ece = ece_binary(yprob, ys, bins=ece_bins) if ys else 0.0
    auroc = compute_auroc(yprob, ys)
    auprc = compute_auprc(yprob, ys)
    return {
        'f1_positive': f1_pos,
        'accuracy': acc,
        'brier': brier,
        'ece': ece,
        'auroc': auroc,
        'auprc': auprc,
    }


def eval_step_completion(pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]], policy: UnitPolicy, ucum: Dict[str, str]) -> Dict[str, float]:
    action_em = []
    slotf = []
    fmt_errs = []
    for pr, gt in pairs:
        pp = pr['prediction']
        gp = gt['ground_truth']
        act_pred = str(pp.get('action', '')).strip().upper()
        act_true = str(gp.get('action', '')).strip().upper()
        action_em.append(1.0 if act_pred == act_true else 0.0)
        f1, fatal = slot_f1(pp.get('slots') or {}, gp.get('slots') or {}, ucum, policy)
        slotf.append(f1)
        fmt_errs.append(1.0 if fatal else 0.0)
    action_em_mean = sum(action_em) / len(action_em) if action_em else 0.0
    slotf_mean = sum(slotf) / len(slotf) if slotf else 0.0
    fer = sum(fmt_errs) / len(fmt_errs) if fmt_errs else 0.0

    raw_step_completion_score = 0.8 * action_em_mean + 0.2 * slotf_mean

    penalty_factor = 1.0 - fer
    penalty_factor = max(0.0, min(1.0, penalty_factor))  # clamp
    step_completion_score = raw_step_completion_score * penalty_factor
    return {
        'step_completion_score': step_completion_score,
        'action_em': action_em_mean,
        'slot_f1': slotf_mean,
        'format_error_rate': fer,
    }

def eval_rationalization(
    pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]],
    stopwords: set
) -> Dict[str, Optional[float]]:
    cov_f1s: List[float] = []
    rouge_ls: List[float] = []
    bleus: List[float] = []

    # For BERTScore
    bs_preds: List[str] = []
    bs_gold: List[str] = []

    for pr, gt in pairs:
        pred = pr['prediction'].get('gold_rationale', '') or ''
        gold = gt['ground_truth'].get('gold_rationale', '') or ''

        cov_f1s.append(token_f1(pred, gold, stopwords))

        rouge_ls.append(rouge_l_f1(pred, gold))

        bleus.append(bleu_score(pred, gold))

        if bertscore is not None:
            bs_preds.append(pred)
            bs_gold.append(gold)

    coverage = sum(cov_f1s) / len(cov_f1s) if cov_f1s else 0.0
    rougeL = sum(rouge_ls) / len(rouge_ls) if rouge_ls else 0.0
    bleu = sum(bleus) / len(bleus) if bleus else 0.0

    bert_f1: Optional[float] = None
    if bertscore is not None and bs_preds:
        P, R, F = bertscore(bs_preds, bs_gold, lang="en", rescale_with_baseline=True)
        bert_f1 = float(F.mean().item())

    return {
        'coverage_f1': coverage,
        'rougeL_f1': rougeL,
        'bleu': bleu,
        'bert_score_f1': bert_f1,   # None if bert-score is not installed
        'contradiction_rate': None,
        'role_use_accuracy': None,
    }

# ------------------------- Aggregation -------------------------

def macro_average(values: List[float]) -> float:
    vals = [v for v in values if v is not None]
    return sum(vals) / len(vals) if vals else 0.0

# --------------------------- Runner ----------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pred', required=True)
    ap.add_argument('--gt', required=True)
    ap.add_argument('--config', required=True)
    ap.add_argument('--ucum', default=None, help='Optional UCUM map YAML')
    ap.add_argument('--out', default='report.json')
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, 'r', encoding='utf-8'))

    preds = read_jsonl(args.pred)
    gts = read_jsonl(args.gt)

    # index by task_id
    pred_map: Dict[str, Dict[str, Any]] = {r['task_id']: r for r in preds}
    gt_map: Dict[str, Dict[str, Any]] = {r['task_id']: r for r in gts}
    common_ids = [tid for tid in pred_map.keys() if tid in gt_map]

    # Segment based on benchmark_id
    id_to_bench: Dict[str, Optional[int]] = {}
    for tid in common_ids:
        b_int = parse_benchmark_id_from_task_id(tid)
        id_to_bench[tid] = b_int

    ids_1_400 = [tid for tid in common_ids
                 if id_to_bench.get(tid) is not None and 1 <= id_to_bench[tid] <= 400]
    ids_401_500 = [tid for tid in common_ids
                   if id_to_bench.get(tid) is not None and 401 <= id_to_bench[tid] <= 500]

    # Step completion policies from YAML
    ucum = load_ucum_map(args.ucum)
    unit_cfg = (cfg.get('tasks', {})
                  .get('step_completion', {})
                  .get('unit_system', {})
                  .get('compare', {}))
    policy = UnitPolicy(
        abs_tol_temp=unit_cfg.get('absolute', {}).get('temperature', {}).get('tol', 1.0),
        rel_tol_amount=unit_cfg.get('relative', {}).get('amount', {}).get('tol', 0.05),
        rel_tol_time=unit_cfg.get('relative', {}).get('time', {}).get('tol', 0.10),
    )

    # ECE bins
    cc_ece_bins = 10
    sv_ece_bins = 10
    cv_ece_bins = 10
    try:
        cc_ece_bins = (cfg['tasks']['contrastive_choice']['secondary_metrics'][2]
                        .get('metric_params', {}).get('bins', 10))
    except Exception:
        pass
    try:
        sv_ece_bins = (cfg['tasks']['step_validation']['secondary_metrics'][2]
                        .get('metric_params', {}).get('bins', 10))
    except Exception:
        pass
    try:
        cv_ece_bins = (cfg['tasks']['condition_validation']['secondary_metrics'][2]
                        .get('metric_params', {}).get('bins', 10))
    except Exception:
        pass

    def build_groups(id_list: List[str]) -> Dict[str, List[Tuple[Dict[str, Any], Dict[str, Any]]]]:
        """Group the specified id subset by task_type."""
        groups: Dict[str, List[Tuple[Dict[str, Any], Dict[str, Any]]]] = defaultdict(list)
        for tid in id_list:
            pr = pred_map[tid]
            gt = gt_map[tid]
            ttype_p = pr.get('task_type')
            ttype_g = gt.get('task_type')
            if ttype_p != ttype_g:
                continue
            groups[ttype_p].append((pr, gt))
        return groups

    def evaluate_groups(groups: Dict[str, List[Tuple[Dict[str, Any], Dict[str, Any]]]]) -> Dict[str, Any]:
        """Compute complete task-level + overall metrics for a groups (some subset)."""
        report = {
            'version': cfg.get('version', 1),
            'counts': {k: len(v) for k, v in groups.items()},
            'tasks': {},
        }

        # ordering
        if groups.get('ordering'):
            report['tasks']['ordering'] = eval_ordering(groups['ordering'])

        # contrastive_choice
        if groups.get('contrastive_choice'):
            report['tasks']['contrastive_choice'] = eval_contrastive(
                groups['contrastive_choice'], ece_bins=cc_ece_bins
            )

        # step_validation
        if groups.get('step_validation'):
            report['tasks']['step_validation'] = eval_binary(
                groups['step_validation'], ece_bins=sv_ece_bins
            )

        # condition_validation
        if groups.get('condition_validation'):
            report['tasks']['condition_validation'] = eval_binary(
                groups['condition_validation'], ece_bins=cv_ece_bins
            )

        # step_completion
        if groups.get('step_completion'):
            report['tasks']['step_completion'] = eval_step_completion(
                groups['step_completion'], policy, ucum
            )

        # rationalization
        if groups.get('rationalization'):
            stop = EN_STOP.copy()
            report['tasks']['rationalization'] = eval_rationalization(
                groups['rationalization'], stop
            )

        # Primary overall macro average over available primary metrics
        primary_map = {
            'ordering': 'pairwise_accuracy',
            'contrastive_choice': 'top1_accuracy',
            'step_validation': 'f1_positive',
            'condition_validation': 'f1_positive',
            'step_completion': 'step_completion_score',
            'rationalization': 'coverage_f1',
        }

        primary_values = []
        for task, key in primary_map.items():

            # If the key is not in groups at all, it means this split has no such task, skip directly.
            if task not in groups:
                continue

            # If this task exists, check if the model computed the corresponding primary metric
            task_metrics = report['tasks'].get(task)
            if task_metrics is not None and key in task_metrics:
                primary_values.append(float(task_metrics[key]))
            else:
                # GT has this task, but the model has no valid metrics at all (e.g., no prediction at all / all crashed),
                # Explicitly record as 0 points here to avoid being silently skipped.
                primary_values.append(0.0)

        report['primary_overall'] = macro_average(primary_values)

        return report

    # Three subsets: 1–400, 401–500, overall
    groups_all = build_groups(common_ids)
    groups_1_400 = build_groups(ids_1_400)
    groups_401_500 = build_groups(ids_401_500)

    report_all = evaluate_groups(groups_all)
    report_1_400 = evaluate_groups(groups_1_400)
    report_401_500 = evaluate_groups(groups_401_500)

    full_report = {
        'range_1_400': report_1_400,
        'range_401_500': report_401_500,
        'overall': report_all,
    }

    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(full_report, f, ensure_ascii=False, indent=2)

    print(json.dumps(full_report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
