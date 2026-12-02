"""Fact-prediction evaluation for the generative YES/NO/UNCERTAIN task (B7).

Measured thing: AGREEMENT between the model's answer and the reference-report
LABEL of the observation — not image truth. Targets come only from
supervision-eligible cells (data.label_semantics, task A): YES from a positive
label, NO from an EXPLICIT negative, UNCERTAIN from a hedged mention; unlabelled
and unresolved cells are not evaluated.

The answer is read by SEQUENCE scoring (MedGemmaBackbone.score_candidates): the
log-likelihood of each whole answer word, softmax over the three. v1 compared
the first token of each option, which is biased when an option is not one token
(review; superseded, `predict_fact` is kept only for that legacy readout).
"""
import numpy as np

OPTIONS = ("YES", "NO", "UNCERTAIN")


def predict_for_instances(backbone, instances, log=print):
    """fact_prediction instances -> [{study_id, condition, prediction,
    probabilities, reference, label_state}] (one sequence-scored readout each)."""
    out = []
    for i, inst in enumerate(instances):
        r = backbone.score_candidates(inst["question"], inst.get("images") or None,
                                      candidates=list(OPTIONS))
        out.append({"study_id": inst["study_id"], "condition": inst["condition"],
                    "prediction": OPTIONS[r["argmax"]], "probabilities": r["probabilities"],
                    "n_tokens": r["n_tokens"],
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
        "classes_without_support": [c for c, v in per_class.items() if v["n_reference"] == 0],
        "majority_class_rate": round(float(conf.sum(axis=1).max()) / n, 4),
        "confusion_matrix": {"order": list(OPTIONS), "counts_true_x_pred": conf.tolist()},
        "note": "agreement with the reference-report LABEL, NOT image truth; targets only "
                "from eligible cells (YES positive, NO explicit negative, UNCERTAIN hedged "
                "mention); whole-answer sequence log-likelihood readout",
    }
