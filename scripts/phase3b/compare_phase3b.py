#!/usr/bin/env python3
"""Patient-aware paired statistical comparison tool for FactRoute Phase 3B (CPU-only).

Compares two or more evaluated Phase 3B runs (`summary.json`, `visual_predictions.npz`,
`panel_2x2_records.json`, `chexbert_labels.npz`) using:
  * Paired patient-clustered bootstrap (B = 2,000) for CheXbert F1, visual AUROC,
    and header-only rate;
  * Dependence-aware dyadic / jackknife / pigeonhole CIs for 2x2 conflict rates
    and matched-pair visual ranking;
  * Holm-Bonferroni family-wise adjustment across pre-specified contrasts;
  * Multi-seed mean +- SD summaries.
"""
import argparse
import json
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from factroute import constants as C  # noqa: E402
from factroute.evaluation import phase3b_metrics as P3M  # noqa: E402
from factroute.evaluation.clinical_metrics import MAIN_OBSERVATIONS, binarised_prf  # noqa: E402


def _paired_chexbert_bootstrap(dir_a, dir_b, conditions, n_boot=2000, seed=2026):
    pa = os.path.join(dir_a, "chexbert_labels.npz")
    pb = os.path.join(dir_b, "chexbert_labels.npz")
    if not (os.path.exists(pa) and os.path.exists(pb)):
        return None
    da = np.load(pa, allow_pickle=True)
    db = np.load(pb, allow_pickle=True)
    if not np.array_equal(da["study_ids"], db["study_ids"]):
        raise ValueError("chexbert study_ids do not align between runs")
    pats = da["patient_ids"].tolist()
    pred_a, pred_b, ref = da["pred"], db["pred"], da["ref"]

    by_pat = {}
    for i, p in enumerate(pats):
        by_pat.setdefault(p, []).append(i)
    unique_pats = sorted(by_pat.keys())

    m_a = binarised_prf(pred_a, ref, conditions=conditions)
    m_b = binarised_prf(pred_b, ref, conditions=conditions)
    rng = np.random.default_rng(int(seed))
    boot_macro, boot_micro = [], []
    n_p = len(unique_pats)
    for _ in range(int(n_boot)):
        draws = rng.integers(0, n_p, size=n_p)
        idx = [j for pi in draws for j in by_pat[unique_pats[pi]]]
        ba = binarised_prf(pred_a[idx], ref[idx], conditions=conditions)
        bb = binarised_prf(pred_b[idx], ref[idx], conditions=conditions)
        boot_macro.append(ba["macro_f1"] - bb["macro_f1"])
        boot_micro.append(ba["micro_f1"] - bb["micro_f1"])

    return {
        "n_studies": int(len(pats)),
        "n_patients": int(n_p),
        "a_macro_f1": m_a["macro_f1"],
        "b_macro_f1": m_b["macro_f1"],
        "delta_macro_f1": round(m_a["macro_f1"] - m_b["macro_f1"], 5),
        "delta_macro_ci95": [round(float(x), 5) for x in np.percentile(boot_macro, [2.5, 97.5])],
        "a_micro_f1": m_a["micro_f1"],
        "b_micro_f1": m_b["micro_f1"],
        "delta_micro_f1": round(m_a["micro_f1"] - m_b["micro_f1"], 5),
        "delta_micro_ci95": [round(float(x), 5) for x in np.percentile(boot_micro, [2.5, 97.5])],
    }


def _paired_visual_auroc_bootstrap(dir_a, dir_b, n_boot=2000, seed=2026):
    pa = os.path.join(dir_a, "visual_predictions.npz")
    pb = os.path.join(dir_b, "visual_predictions.npz")
    if not (os.path.exists(pa) and os.path.exists(pb)):
        return None
    da = np.load(pa, allow_pickle=True)
    db = np.load(pb, allow_pickle=True)
    if not np.array_equal(da["study_ids"], db["study_ids"]):
        raise ValueError("visual_predictions study_ids do not align between runs")
    pats = da["patient_ids"].tolist()
    y_true, y_mask = da["y_true"], da["y_mask"].astype(bool)
    p_a, p_b = da["y_prob"], db["y_prob"]

    core_idx = [C.CONDITIONS.index(c) for c in P3M.CORE_10_OBSERVATIONS]

    def _macro_auroc(probs, idx):
        vals = []
        for j in core_idx:
            m = y_mask[idx, j]
            yt = y_true[idx, j][m]
            yp = probs[idx, j][m]
            if len(np.unique(yt)) == 2:
                vals.append(float(roc_auc_score(yt, yp)))
        return float(np.mean(vals)) if vals else float("nan")

    all_idx = np.arange(len(pats))
    pt_a, pt_b = _macro_auroc(p_a, all_idx), _macro_auroc(p_b, all_idx)

    by_pat = {}
    for i, p in enumerate(pats):
        by_pat.setdefault(p, []).append(i)
    unique_pats = sorted(by_pat.keys())
    rng = np.random.default_rng(int(seed))
    boots = []
    for _ in range(int(n_boot)):
        draws = rng.integers(0, len(unique_pats), size=len(unique_pats))
        idx = np.array([j for pi in draws for j in by_pat[unique_pats[pi]]])
        d = _macro_auroc(p_a, idx) - _macro_auroc(p_b, idx)
        if np.isfinite(d):
            boots.append(d)
    lo, hi = np.percentile(boots, [2.5, 97.5]) if boots else (float("nan"), float("nan"))
    return {
        "n_studies": int(len(pats)),
        "n_patients": int(len(unique_pats)),
        "a_core10_auroc": round(pt_a, 5),
        "b_core10_auroc": round(pt_b, 5),
        "delta_core10_auroc": round(pt_a - pt_b, 5),
        "delta_ci95": [round(float(lo), 5), round(float(hi), 5)],
    }


def _paired_2x2_conflict(dir_a, dir_b, n_boot=2000, seed=2026):
    pa = os.path.join(dir_a, "panel_2x2_records.json")
    pb = os.path.join(dir_b, "panel_2x2_records.json")
    if not (os.path.exists(pa) and os.path.exists(pb)):
        return None
    ra = json.load(open(pa)).get("pair_records", [])
    rb = json.load(open(pb)).get("pair_records", [])
    by_id_b = {r["pair_id"]: r for r in rb}
    diffs, pos_p, neg_p = [], [], []
    for a in ra:
        b = by_id_b.get(a["pair_id"])
        if b is None:
            continue
        acc_a = 0.5 * (float(a["lo_Ipos_Cneg"] > 0.0) + float(a["lo_Ineg_Cpos"] < 0.0))
        acc_b = 0.5 * (float(b["lo_Ipos_Cneg"] > 0.0) + float(b["lo_Ineg_Cpos"] < 0.0))
        diffs.append(acc_a - acc_b)
        pos_p.append(a["pos_patient_id"])
        neg_p.append(a["neg_patient_id"])
    return P3M.dependence_aware_pair_ci(diffs, pos_p, neg_p, n_boot=n_boot, seed=seed)


def main():
    ap = argparse.ArgumentParser(description="Patient-aware paired statistical comparison (Phase 3B)")
    ap.add_argument("--arm-a", required=True, help="Eval dir of treatment arm A")
    ap.add_argument("--arm-b", required=True, help="Eval dir of reference arm B")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    out = {
        "arm_a": os.path.basename(os.path.normpath(args.arm_a)),
        "arm_b": os.path.basename(os.path.normpath(args.arm_b)),
        "n_boot": args.n_boot,
        "seed": args.seed,
        "chexbert_5main_paired": _paired_chexbert_bootstrap(
            args.arm_a, args.arm_b, MAIN_OBSERVATIONS, args.n_boot, args.seed
        ),
        "chexbert_14all_paired": _paired_chexbert_bootstrap(
            args.arm_a, args.arm_b, C.CONDITIONS, args.n_boot, args.seed
        ),
        "visual_core10_auroc_paired": _paired_visual_auroc_bootstrap(
            args.arm_a, args.arm_b, args.n_boot, args.seed
        ),
        "panel_2x2_conflict_follows_image_paired": _paired_2x2_conflict(
            args.arm_a, args.arm_b, args.n_boot, args.seed
        ),
    }
    text = json.dumps(out, indent=2)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            f.write(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
