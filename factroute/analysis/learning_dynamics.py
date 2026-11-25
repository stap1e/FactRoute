"""Learning dynamics (spec §12.5): probe/report/fact metrics per checkpoint.

Sweeps {initial, early, middle, final} checkpoints; per checkpoint records
probe accuracy / report fact accuracy / candidate failure rates. The
failure-type rates are CANDIDATE categories (spec §12.2: never presented as
confirmed causal types).

Candidate typing — ONE definition, shared with routing.learning_state
(v1 had two inconsistent ones and counted success as an "expression" failure,
review MJ-03):

    probe ok   report ok                     success
    probe ok   report wrong                  utilisation OR expression
    probe miss report wrong                  acquisition
    probe miss report ok                     language_shortcut_or_probe_limit
    label unreliable                         unclassified

"probe" = independent linear probe on frozen vision features;
"report" = the fact in the generated report (or the report-level judgement).

With only those two instruments "probe ok, report wrong" cannot tell whether
the model failed to USE the information (its own fact judgement is also wrong)
or failed to EXPRESS it (its judgement is right but the report omits it). Pass
the optional third instrument `judgement` (the model's constrained fact
readout, MedGemmaBackbone.predict_fact) to split the category:

    probe ok  judgement ok  report wrong      expression
    probe ok  judgement wrong                 utilization

Without it, the mass is reported under "utilization" and
`expression_resolved` is False — the "expression" bucket is NOT silently zero.
"""
import csv
import os

CATEGORIES = ("acquisition", "utilization", "expression", "language_shortcut_or_probe_limit",
              "success", "unclassified")


def candidate_type(probe_correct, report_correct, judgement_correct=None):
    """One (probe, report[, judgement]) triple -> candidate category name."""
    if probe_correct and report_correct:
        return "success"
    if probe_correct and not report_correct:
        if judgement_correct is None:
            return "utilization"           # utilization OR expression: not resolvable here
        return "expression" if judgement_correct else "utilization"
    if not probe_correct and not report_correct:
        return "acquisition"
    return "language_shortcut_or_probe_limit"


def candidate_failure_types(probe_pred, probe_ok_mask, report_pred, report_ok_mask,
                            judgement_pred=None):
    """Element-wise candidate classification (§12.2 table).

    probe_pred / report_pred / judgement_pred: per-fact CORRECTNESS booleans
    (historical argument names); *_ok_mask marks label reliability. Returns
    counts per category (all CATEGORIES keys present, so an unassignable bucket
    is visible instead of missing) and whether "expression" was resolvable.
    """
    if not (len(probe_pred) == len(probe_ok_mask) == len(report_pred) == len(report_ok_mask)):
        raise ValueError("probe/report correctness and reliability masks must be aligned")
    if judgement_pred is not None and len(judgement_pred) != len(probe_pred):
        raise ValueError("judgement_pred must be aligned with probe_pred")
    counts = {k: 0 for k in CATEGORIES}
    resolved = judgement_pred is not None
    for i, (pp, pok, rp, rok) in enumerate(zip(probe_pred, probe_ok_mask, report_pred, report_ok_mask)):
        if not (pok and rok):
            counts["unclassified"] += 1
        else:
            counts[candidate_type(bool(pp), bool(rp),
                                  None if judgement_pred is None else bool(judgement_pred[i]))] += 1
    total = sum(counts.values()) or 1
    return {k: {"count": v, "rate": round(v / total, 4)} for k, v in counts.items()} | \
        {"expression_resolved": resolved}


def write_learning_dynamics(rows, out_csv):
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    fields = ["checkpoint", "probe_acc", "report_fact_acc", "failure_counts"]
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return out_csv
