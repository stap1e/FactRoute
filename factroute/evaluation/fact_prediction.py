"""Fact-prediction evaluation for the generative YES/NO/UNCERTAIN task (B7).

v1 had no evaluation entry for B7: scripts/evaluate.py evaluated every non-B6
method as report generation (review MJ-07), although RESULTS.md cites a
"judgement-level macro F1".

Measured thing: AGREEMENT between the model's constrained answer and the
STORED LABEL of the reference report (1.0 YES / 0.0 NO / -1.0 UNCERTAIN) — not
image truth. The answer is the first-token readout over the three option words
(MedGemmaBackbone.predict_fact); that is an approximation for multi-token
options (UNCERTAIN starts with a shared sub-word).
"""
import numpy as np

OPTIONS = ("YES", "NO", "UNCERTAIN")


def predict_for_instances(backbone, instances, log=print):
    """fact_prediction instances -> [{study_id, condition, prediction,
    probabilities, reference, label_state}]."""
    out = []
    for i, inst in enumerate(instances):
        r = backbone.predict_fact(inst["question"], images=inst.get("images") or None)
        out.append({"study_id": inst["study_id"], "condition": inst["condition"],
                    "prediction": OPTIONS[r["argmax"]], "probabilities": r["probabilities"],
                    "reference": inst["target"], "label_state": inst["label_state"]})
        if (i + 1) % 200 == 0:
            log(f"[fact-prediction] {i + 1}/{len(instances)}")
    return out


def fact_prediction_metrics(records):
    """records from predict_for_instances -> per-class P/R/F1, macro-F1,
    accuracy, confusion matrix and the majority-class baseline."""
    if not records:
        raise ValueError("no fact-prediction records")
    conf = np.zeros((len(OPTIONS), len(OPTIONS)), dtype=int)      # [true, predicted]
    for r in records:
        if r["reference"] not in OPTIONS or r["prediction"] not in OPTIONS:
            raise ValueError(f"unknown verdict pair {r['reference']!r}/{r['prediction']!r}")
        conf[OPTIONS.index(r["reference"]), OPTIONS.index(r["prediction"])] += 1
    per_class = {}
    for j, name in enumerate(OPTIONS):
        tp = int(conf[j, j])
        pred, true = int(conf[:, j].sum()), int(conf[j].sum())
        p = tp / pred if pred else 0.0
        rec = tp / true if true else 0.0
        per_class[name] = {"precision": round(p, 4), "recall": round(rec, 4),
                           "f1": round(2 * p * rec / (p + rec), 4) if p + rec else 0.0,
                           "n_reference": true}
    n = int(conf.sum())
    f1s = [v["f1"] for v in per_class.values() if v["n_reference"] > 0]
    return {
        "n": n,
        "accuracy": round(float(np.trace(conf)) / n, 4),
        "macro_f1": round(float(np.mean(f1s)), 4) if f1s else 0.0,
        "per_class": per_class,
        "majority_class_rate": round(float(conf.sum(axis=1).max()) / n, 4),
        "confusion_matrix": {"order": list(OPTIONS), "counts_true_x_pred": conf.tolist()},
        "note": "agreement with the STORED LABEL of the reference report, NOT image truth; "
                "0.0 labels are negative-or-unmentioned in this source; first-token "
                "constrained readout",
    }
