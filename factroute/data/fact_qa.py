"""Generative medical fact QA (task D): the fact-supervision stream of B2 / B7.

An instance is image(s) + the standardized question of one observation
(pair_builder.fact_question) -> the answer word. A target exists only for a
supervision-eligible cell (data.label_semantics): YES for a positive label, NO
for an EXPLICIT negative, UNCERTAIN for a hedged mention. Unlabelled, merged-
zero and conflicting cells never produce an instance, so a study without an
eligible cell simply contributes nothing.

Exposure is controlled explicitly (`interleave`): B2 keeps every report
instance and adds `per_report` QA instances per report — class-balanced as far
as the labels allow, capped per study, drawn deterministically from the seed.
B7 takes the same QA sample without the report instances, so it trains on the
same fact supervision and budget as B2.

The loss is the language model's own token CE on the answer (losses.
fact_qa_loss), so it reaches the LM LoRA weights; nothing here reads frozen
projector features.
"""
from collections import Counter

import numpy as np

from .pair_builder import build_instances, FACT_ANSWERS


def build_fact_qa_instances(entries, split=None):
    """Eligible fact-QA instances (image + question -> YES / NO / UNCERTAIN)."""
    return build_instances(entries, "fact_prediction", split=split)


def _quotas(available, n_total):
    """Split n_total over the classes: equal shares, with the room a class lacks
    redistributed over the others (water filling)."""
    quota = {c: 0 for c in available}
    remaining, open_classes = int(n_total), [c for c in sorted(available) if available[c] > 0]
    while remaining > 0 and open_classes:
        share = remaining // len(open_classes)
        if share == 0:                              # fewer slots than classes: in class order
            for c in open_classes[:remaining]:
                quota[c] += 1
            remaining = 0
            break
        progressed = False
        for c in list(open_classes):
            take = min(available[c] - quota[c], share)
            quota[c] += take
            remaining -= take
            progressed = progressed or take > 0
            if quota[c] >= available[c]:
                open_classes.remove(c)
        if not progressed:
            break
    return quota


def sample_balanced(qa_instances, n_total, rng, max_per_study=None, key="target"):
    """Class-balanced, study-capped sample of instances + its summary.

    `key` names the field to balance (the QA answer by default; B4 balances the
    (statement type, verdict) stratum). Deterministic for (instances, n_total,
    state of `rng`, max_per_study) and independent of the input order.
    """
    insts = sorted(qa_instances, key=lambda i: (i["study_id"], str(i.get("condition", i.get("claim", "")))))
    classes = sorted({str(i[key]) for i in insts}) or list(FACT_ANSWERS)
    by_class = {a: [i for i in insts if str(i[key]) == a] for a in classes}
    available = {a: len(v) for a, v in by_class.items()}
    n_total = min(int(n_total), len(insts))
    quota = _quotas(available, n_total) if n_total > 0 else {a: 0 for a in available}
    per_study, chosen = Counter(), []
    for answer in classes:
        pool = by_class[answer]
        taken = 0
        for j in rng.permutation(len(pool)):
            if taken >= quota[answer]:
                break
            inst = pool[j]
            if max_per_study and per_study[inst["study_id"]] >= int(max_per_study):
                continue
            chosen.append(inst)
            per_study[inst["study_id"]] += 1
            taken += 1
    chosen = [chosen[j] for j in rng.permutation(len(chosen))]
    return chosen, {
        "n_requested": int(n_total), "n_sampled": len(chosen), "balanced_by": key,
        "available_by_class": available,
        "sampled_by_class": {a: sum(1 for i in chosen if str(i[key]) == a) for a in classes},
        "quota_by_class": quota,
        "n_studies": len(per_study), "max_per_study": max_per_study,
    }


def interleave(report_instances, qa_instances, per_report=1.0, max_per_study=2, seed=2026,
               key="target"):
    """Training list of B2 (or B4): all report instances + `per_report`
    auxiliary instances per report (class-balanced, capped per study), shuffled
    by the seed. Returns (instances, summary). A pure function of its arguments.
    """
    reports = sorted(report_instances, key=lambda i: (i["study_id"], i["task"]))
    n_qa = int(round(float(per_report) * len(reports)))
    rng = np.random.default_rng(int(seed))
    qa, summary = sample_balanced(qa_instances, n_qa, rng, max_per_study, key=key)
    combined = reports + qa
    combined = [combined[j] for j in rng.permutation(len(combined))]
    summary = {"n_report": len(reports), "per_report": float(per_report),
               "n_auxiliary": len(qa), "n_fact_qa": len(qa),
               "fact_qa_fraction_of_instances": round(len(qa) / max(len(combined), 1), 4),
               **summary}
    return combined, summary


def exposure_report(instances):
    """What a training list exposes: instances per task and per QA answer."""
    tasks = Counter(i["task"] for i in instances)
    answers = Counter(i["target"] for i in instances if i["task"] == "fact_prediction")
    return {"n_instances": len(instances), "by_task": dict(tasks),
            "fact_qa_by_answer": dict(answers),
            "n_studies": len({i["study_id"] for i in instances})}


__all__ = ["build_fact_qa_instances", "sample_balanced", "interleave", "exposure_report"]
