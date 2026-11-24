"""Image interventions (spec §12.3): does the model actually READ the image?

Variants: correct / none / blank / noise / random-patient / matched
positive-vs-negative. OOD auxiliaries (blank, noise) are reported SEPARATELY
from the in-distribution matched contrast, which controls view position and
co-occurring labels. Metrics per variant: fact-change rate and
CORRECT-change rate (output changing is not understanding).
"""
import numpy as np
import torch
from PIL import Image


def blank_image(size=(896, 896)):
    return Image.new("RGB", size, (0, 0, 0))


def noise_image(size=(896, 896), seed=0):
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 255, size=(*size, 3), dtype=np.uint8)
    return Image.fromarray(arr)


def random_patient_image(pool, rng):
    return Image.open(rng.choice(pool)).convert("RGB")


def matched_counterfactual_pairs(entries, condition, seed=2026):
    """Pairs (positive study, negative study) matched on view position and
    WITHOUT the other condition-positive confounds (greedy on co-occurring
    positives). In-distribution; images from the TEST pool are excluded here —
    callers pass train-split entries."""
    rng = np.random.default_rng(seed)
    pos = [e for e in entries if e.labels.get(condition) == 1.0]
    neg = [e for e in entries if e.labels.get(condition) == 0.0]
    pairs = []
    for p in pos:
        cands = [n for n in neg if n.views[0] == p.views[0]]
        if not cands:
            continue
        # fewest shared positive conditions
        pset = {c for c, v in p.labels.items() if v == 1.0}
        cands.sort(key=lambda n: len({c for c, v in n.labels.items()
                                      if v == 1.0} & pset))
        pairs.append((p, cands[0]))
        if len(pairs) >= 50:
            break
    _ = rng
    return pairs


def intervention_report(condition_accuracy_by_variant):
    """condition_accuracy_by_variant: {variant: {correct_change, changed, n}}"""
    rows = {}
    for variant, m in condition_accuracy_by_variant.items():
        rows[variant] = {
            "change_rate": round(m["changed"] / m["n"], 4) if m["n"] else 0.0,
            "correct_change_rate": round(m["correct_change"] / m["n"], 4) if m["n"] else 0.0,
            "n": m["n"],
        }
    return rows


def visual_dependency_gap(correct_acc, no_image_acc):
    """H2 instrument: performance drop when the image is removed."""
    return round(correct_acc - no_image_acc, 4)
