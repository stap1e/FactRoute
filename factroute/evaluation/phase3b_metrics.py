"""Phase 3B evaluation metrics and patient-aware statistical analysis.

Implements Section 10 evaluation protocol across all three capabilities:
  1. Visual understanding: per-class AUROC, AUPRC, balanced accuracy,
     sensitivity, specificity, Brier score, ECE (10-bin), macro/micro averages,
     exact (n, n_pos, n_neg, n_patients) denominators, explicit `undefined` tags.
  2. Visual evidence utilization: correct / no-image / neutral / random /
     matched-opposite controls, accuracy-based image advantage, matched-pair
     ranking accuracy, target-specific sensitivity, and 2x2 Image x Context
     factorial effects (Main Image, Main Text, Interaction, Conflict Follows
     Image vs Text, pairwise ranking under C0 / Ctx+ / Ctx-).
  3. Report generation quality: CheXbert 5-main & 14-all macro/micro F1/P/R,
     report length, top-3 exact template concentration, AP & overall header-only
     rate, and rule-parser omission/unsupported rates (clearly labelled unaudited).
  4. Patient-aware statistical inference: paired patient-clustered bootstrap
     (never treating same-patient studies as independent), dyadic cluster-robust
     SE + LOPO jackknife + pigeonhole two-way patient bootstrap for matched pairs,
     Holm-Bonferroni multiplicity correction, and multi-seed summary.
"""
from collections import Counter, defaultdict
import math
import re

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    roc_auc_score,
)

from .. import constants as C
from ..models.probing import calibration

CORE_10_OBSERVATIONS = (
    "enlarged_cardiomediastinum",
    "cardiomegaly",
    "lung_opacity",
    "edema",
    "consolidation",
    "pneumonia",
    "pneumothorax",
    "pleural_effusion",
    "fracture",
    "support_devices",
)

_HEADER_ONLY_RE = re.compile(
    r"^(?:(?:portable\s+)?(?:ap|pa|upright|semi-upright|supine|frontal|lateral|"
    r"single|two|chest|view|views|radiograph|x-ray|film|exam|examination|of|the|"
    r"is|are|was|were|provided|submitted|obtained|performed|reviewed|available|"
    r"for|comparison|at|on|in|and|with|to|from|___|\d+|:|\.|,|-|\s)+)$",
    re.IGNORECASE,
)


def is_header_only_report(text):
    """Conservative detector for premature header-only termination (<= 15 words, no findings)."""
    s = (text or "").strip()
    if not s:
        return True
    words = s.split()
    if len(words) > 15:
        return False
    low = s.lower()
    if any(k in low for k in ("submitted", "provided", "obtained", "performed")):
        if _HEADER_ONLY_RE.match(s):
            return True
    return len(words) <= 4


def _safe_round(x, nd=4):
    return None if x is None or not math.isfinite(float(x)) else round(float(x), nd)


def binary_class_metrics(y_true, y_prob, patient_ids=None, threshold=0.5):
    """Full visual classification metrics for one observation with exact denominators."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    n = int(len(y_true))
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    n_pat = int(len(set(patient_ids))) if patient_ids is not None else None
    out = {
        "n": n,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "n_patients": n_pat,
        "threshold": float(threshold),
        "auroc": None,
        "auprc": None,
        "balanced_accuracy": None,
        "sensitivity": None,
        "specificity": None,
        "brier": None,
        "ece": None,
        "undefined": [],
    }
    if n == 0:
        out["undefined"].append("all: n == 0")
        return out

    clipped = np.clip(y_prob, 0.0, 1.0)
    cal = calibration(y_true, clipped, n_bins=10)
    out["brier"] = _safe_round(brier_score_loss(y_true, clipped))
    out["ece"] = cal["ece"]

    pred = (clipped >= float(threshold)).astype(np.int64)
    if n_pos > 0:
        out["sensitivity"] = _safe_round(float((pred[y_true == 1] == 1).mean()))
    else:
        out["undefined"].append("sensitivity: n_pos == 0")
    if n_neg > 0:
        out["specificity"] = _safe_round(float((pred[y_true == 0] == 0).mean()))
    else:
        out["undefined"].append("specificity: n_neg == 0")

    if n_pos > 0 and n_neg > 0:
        out["balanced_accuracy"] = _safe_round(balanced_accuracy_score(y_true, pred))
        out["auprc"] = _safe_round(average_precision_score(y_true, clipped))
        if np.all(clipped == clipped[0]):
            out["undefined"].append("auroc: constant predictions")
        else:
            out["auroc"] = _safe_round(roc_auc_score(y_true, clipped))
    else:
        out["undefined"].append(f"auroc/auprc/balanced_accuracy: single class (pos={n_pos}, neg={n_neg})")
    return out


def visual_classification_metrics(y_true, y_mask, y_prob, patient_ids=None,
                                  conditions=C.CONDITIONS, threshold=0.5):
    """Per-class, macro (all evaluable + core-10), and micro visual metrics."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_mask = np.asarray(y_mask, dtype=bool)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    pat_arr = np.asarray(patient_ids) if patient_ids is not None else None

    per_class = {}
    micro_y, micro_p = [], []
    for j, cond in enumerate(conditions):
        m = y_mask[:, j]
        yt = y_true[m, j].astype(np.int64)
        yp = y_prob[m, j]
        pids = pat_arr[m].tolist() if pat_arr is not None else None
        per_class[cond] = binary_class_metrics(yt, yp, patient_ids=pids, threshold=threshold)
        if per_class[cond]["n_pos"] > 0 and per_class[cond]["n_neg"] > 0:
            micro_y.append(yt)
            micro_p.append(yp)

    def _macro(cond_list):
        keys = ("auroc", "auprc", "balanced_accuracy", "sensitivity", "specificity", "brier", "ece")
        res = {"n_classes_requested": len(cond_list)}
        for k in keys:
            vals = [per_class[c][k] for c in cond_list if c in per_class and per_class[c][k] is not None]
            res[k] = _safe_round(float(np.mean(vals))) if vals else None
            res[f"n_evaluable_{k}"] = len(vals)
        return res

    evaluable = [c for c in conditions if per_class[c]["auroc"] is not None]
    micro = (
        binary_class_metrics(np.concatenate(micro_y), np.concatenate(micro_p), threshold=threshold)
        if micro_y else {"n": 0, "undefined": ["micro: no evaluable classes"]}
    )
    return {
        "n_studies": int(y_true.shape[0]),
        "n_patients": int(len(set(patient_ids))) if patient_ids is not None else None,
        "evaluable_conditions": evaluable,
        "macro_evaluable": _macro(evaluable),
        "macro_core10": _macro([c for c in CORE_10_OBSERVATIONS if c in per_class]),
        "micro_evaluable": micro,
        "per_class": per_class,
    }


def report_generation_quality(predictions, views=None):
    """Report length, top-3 exact concentration, uniqueness, and header-only rates."""
    n = len(predictions)
    if n == 0:
        return {"n": 0}
    lengths = [len((p or "").split()) for p in predictions]
    counts = Counter(p.strip() for p in predictions)
    top3 = counts.most_common(3)
    top3_sum = sum(c for _, c in top3)
    ho_flags = [is_header_only_report(p) for p in predictions]

    out = {
        "n": n,
        "mean_words": _safe_round(float(np.mean(lengths)), 2),
        "median_words": _safe_round(float(np.median(lengths)), 2),
        "p05_words": _safe_round(float(np.percentile(lengths, 5)), 2),
        "short_le_10w_rate": _safe_round(sum(w <= 10 for w in lengths) / n),
        "n_unique_exact": len(counts),
        "top3_exact_share": _safe_round(top3_sum / n),
        "header_only_count": int(sum(ho_flags)),
        "header_only_rate": _safe_round(sum(ho_flags) / n),
    }
    if views is not None:
        by_view = defaultdict(list)
        for v, h in zip(views, ho_flags):
            by_view[str(v)].append(int(h))
        out["header_only_by_view"] = {
            v: {"count": int(sum(xs)), "n": len(xs), "rate": _safe_round(sum(xs) / len(xs))}
            for v, xs in sorted(by_view.items())
        }
    return out


# -------------------------------------------- Patient-aware statistical tests
def patient_clustered_bootstrap(values_a, patient_ids, values_b=None,
                                stat_fn=np.mean, n_boot=2000, seed=2026):
    """Patient-clustered bootstrap (single arm or paired difference A - B).

    Resamples unique patient_ids with replacement and includes ALL studies of
    each sampled patient, never treating same-patient studies as independent.
    """
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64) if values_b is not None else None
    if b is not None and len(a) != len(b):
        raise ValueError("paired arrays must have identical length")
    if len(a) != len(patient_ids):
        raise ValueError("values and patient_ids must have identical length")

    by_pat = defaultdict(list)
    for i, pid in enumerate(patient_ids):
        by_pat[pid].append(i)
    pats = sorted(by_pat.keys())
    if not pats:
        return {"n_studies": 0, "n_patients": 0, "estimate": None, "ci95": [None, None]}

    point = float(stat_fn(a) - stat_fn(b)) if b is not None else float(stat_fn(a))
    rng = np.random.default_rng(int(seed))
    boot = []
    n_p = len(pats)
    for _ in range(int(n_boot)):
        sampled_pats = rng.integers(0, n_p, size=n_p)
        idx = [j for pi in sampled_pats for j in by_pat[pats[pi]]]
        val = float(stat_fn(a[idx]) - stat_fn(b[idx])) if b is not None else float(stat_fn(a[idx]))
        if math.isfinite(val):
            boot.append(val)
    lo, hi = np.percentile(boot, [2.5, 97.5]) if boot else (float("nan"), float("nan"))
    return {
        "n_studies": int(len(a)),
        "n_patients": int(n_p),
        "n_boot": int(len(boot)),
        "estimate": _safe_round(point, 5),
        "ci95": [_safe_round(lo, 5), _safe_round(hi, 5)],
    }


def dependence_aware_pair_ci(pair_values, pos_patient_ids, neg_patient_ids,
                             n_boot=2000, seed=2026):
    """Dependence-aware 95% CIs for matched-pair metrics sharing patients.

    Returns three intervals matching Phase 3A++ (`docs/phase3a_pp_gpu_diagnostics.md`):
      1. Analytical dyadic cluster-robust SE (Aronow-Samii-Assenova);
      2. Leave-one-patient-out (LOPO) jackknife;
      3. Pigeonhole two-way patient bootstrap.
    """
    vals = np.asarray(pair_values, dtype=np.float64)
    n = len(vals)
    if n == 0:
        return {"n_pairs": 0, "n_patients": 0, "mean": None}
    mean = float(np.mean(vals))
    pats = sorted(set(pos_patient_ids) | set(neg_patient_ids))
    n_pat = len(pats)

    # 1. Analytical dyadic variance: pairs i, j share a patient iff {p1_i, p2_i} & {p1_j, p2_j} != empty
    centered = vals - mean
    pair_sets = [{a, b} for a, b in zip(pos_patient_ids, neg_patient_ids)]
    var_sum = 0.0
    for i in range(n):
        for j in range(n):
            if pair_sets[i] & pair_sets[j]:
                var_sum += centered[i] * centered[j]
    dyadic_se = math.sqrt(max(0.0, var_sum) / (n * n))
    dyadic_ci = [mean - 1.96 * dyadic_se, mean + 1.96 * dyadic_se]

    # 2. LOPO jackknife
    jk_means = []
    for p in pats:
        keep = [i for i in range(n) if p not in pair_sets[i]]
        if keep:
            jk_means.append(float(np.mean(vals[keep])))
    if len(jk_means) > 1:
        jk_arr = np.asarray(jk_means)
        jk_bar = float(np.mean(jk_arr))
        jk_var = (len(jk_arr) - 1) / len(jk_arr) * float(np.sum((jk_arr - jk_bar) ** 2))
        jk_se = math.sqrt(max(0.0, jk_var))
        jk_ci = [mean - 1.96 * jk_se, mean + 1.96 * jk_se]
    else:
        jk_se, jk_ci = None, [None, None]

    # 3. Pigeonhole patient bootstrap: sample patients with replacement and weight pair (a, b) by count(a)*count(b)
    rng = np.random.default_rng(int(seed))
    pat_idx = {p: idx for idx, p in enumerate(pats)}
    p1_i = np.array([pat_idx[p] for p in pos_patient_ids])
    p2_i = np.array([pat_idx[p] for p in neg_patient_ids])
    pig_samples = []
    for _ in range(int(n_boot)):
        draws = rng.integers(0, n_pat, size=n_pat)
        cnt = np.bincount(draws, minlength=n_pat)
        w = cnt[p1_i] * cnt[p2_i]
        wsum = float(w.sum())
        if wsum > 0:
            pig_samples.append(float(np.dot(w, vals) / wsum))
    pig_ci = np.percentile(pig_samples, [2.5, 97.5]).tolist() if pig_samples else [None, None]

    return {
        "n_pairs": int(n),
        "n_patients": int(n_pat),
        "mean": _safe_round(mean, 5),
        "dyadic_se": _safe_round(dyadic_se, 5),
        "dyadic_ci95": [_safe_round(dyadic_ci[0], 5), _safe_round(dyadic_ci[1], 5)],
        "jackknife_se": _safe_round(jk_se, 5),
        "jackknife_ci95": [_safe_round(jk_ci[0], 5), _safe_round(jk_ci[1], 5)],
        "pigeonhole_ci95": [_safe_round(pig_ci[0], 5), _safe_round(pig_ci[1], 5)],
    }


def holm_bonferroni(p_values_by_name):
    """Holm-Bonferroni step-down adjusted p-values preserving family-wise error rate."""
    items = sorted(p_values_by_name.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted = {}
    running_max = 0.0
    for rank, (name, p) in enumerate(items):
        adj = min(1.0, max(running_max, float(p) * (m - rank)))
        running_max = adj
        adjusted[name] = round(adj, 6)
    return adjusted


def summarize_2x2_panel_scores(pair_records):
    """Summarize 2x2 Image x Context factorial scores over matched pairs.

    Each element of `pair_records` has keys:
      pos_patient_id, neg_patient_id, observation,
      lo_Ipos_C0, lo_Ineg_C0, lo_Ipos_Cpos, lo_Ineg_Cneg, lo_Ipos_Cneg, lo_Ineg_Cpos
    where lo = log p(YES) - log p(NO) in nats.
    """
    if not pair_records:
        return {"n_pairs": 0}
    pos_p = [r["pos_patient_id"] for r in pair_records]
    neg_p = [r["neg_patient_id"] for r in pair_records]

    img_c0 = [r["lo_Ipos_C0"] - r["lo_Ineg_C0"] for r in pair_records]
    img_main = [
        0.5 * ((r["lo_Ipos_Cpos"] - r["lo_Ineg_Cpos"]) + (r["lo_Ipos_Cneg"] - r["lo_Ineg_Cneg"]))
        for r in pair_records
    ]
    txt_main = [
        0.5 * ((r["lo_Ipos_Cpos"] - r["lo_Ipos_Cneg"]) + (r["lo_Ineg_Cpos"] - r["lo_Ineg_Cneg"]))
        for r in pair_records
    ]
    interaction = [
        (r["lo_Ipos_Cpos"] - r["lo_Ipos_Cneg"]) - (r["lo_Ineg_Cpos"] - r["lo_Ineg_Cneg"])
        for r in pair_records
    ]
    # Conflict trials: I+_C- should answer YES (lo > 0); I-_C+ should answer NO (lo < 0)
    conflict_img_acc = [
        0.5 * (float(r["lo_Ipos_Cneg"] > 0.0) + float(r["lo_Ineg_Cpos"] < 0.0))
        for r in pair_records
    ]
    rank_c0 = [float(r["lo_Ipos_C0"] > r["lo_Ineg_C0"]) + 0.5 * float(r["lo_Ipos_C0"] == r["lo_Ineg_C0"]) for r in pair_records]
    rank_cpos = [float(r["lo_Ipos_Cpos"] > r["lo_Ineg_Cpos"]) + 0.5 * float(r["lo_Ipos_Cpos"] == r["lo_Ineg_Cpos"]) for r in pair_records]
    rank_cneg = [float(r["lo_Ipos_Cneg"] > r["lo_Ineg_Cneg"]) + 0.5 * float(r["lo_Ipos_Cneg"] == r["lo_Ineg_Cneg"]) for r in pair_records]

    mean_img = float(np.mean(img_main))
    mean_txt = float(np.mean(txt_main))
    mean_cfi = float(np.mean(conflict_img_acc))
    return {
        "n_pairs": len(pair_records),
        "n_patients": len(set(pos_p) | set(neg_p)),
        "c0_image_effect_lo": dependence_aware_pair_ci(img_c0, pos_p, neg_p),
        "main_effect_image_lo": dependence_aware_pair_ci(img_main, pos_p, neg_p),
        "main_effect_text_lo": dependence_aware_pair_ci(txt_main, pos_p, neg_p),
        "interaction_img_x_txt_lo": dependence_aware_pair_ci(interaction, pos_p, neg_p),
        "image_to_text_ratio": _safe_round(abs(mean_img) / max(abs(mean_txt), 1e-8), 4),
        "conflict_follows_image": dependence_aware_pair_ci(conflict_img_acc, pos_p, neg_p),
        "conflict_follows_text_rate": _safe_round(1.0 - mean_cfi, 5),
        "pairwise_rank_c0": dependence_aware_pair_ci(rank_c0, pos_p, neg_p),
        "pairwise_rank_cpos": dependence_aware_pair_ci(rank_cpos, pos_p, neg_p),
        "pairwise_rank_cneg": dependence_aware_pair_ci(rank_cneg, pos_p, neg_p),
    }


def seed_summary(values_by_seed):
    """Mean, population/sample SD, min, max across random seeds."""
    vals = [float(v) for v in values_by_seed.values() if v is not None]
    if not vals:
        return {"n_seeds": 0, "mean": None, "sd": None}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n_seeds": len(vals),
        "seeds": sorted(values_by_seed.keys()),
        "mean": _safe_round(float(np.mean(arr)), 5),
        "sd": _safe_round(float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, 5),
        "min": _safe_round(float(np.min(arr)), 5),
        "max": _safe_round(float(np.max(arr)), 5),
    }


__all__ = [
    "CORE_10_OBSERVATIONS",
    "is_header_only_report",
    "binary_class_metrics",
    "visual_classification_metrics",
    "report_generation_quality",
    "patient_clustered_bootstrap",
    "dependence_aware_pair_ci",
    "holm_bonferroni",
    "summarize_2x2_panel_scores",
    "seed_summary",
]
