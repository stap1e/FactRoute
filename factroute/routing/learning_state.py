"""Learning state (spec §14.1): p(s | i, f) as a DISTRIBUTION over the
candidate categories of analysis.learning_dynamics (acquisition, utilization,
expression, language_shortcut_or_probe_limit, success, unclassified) plus
diagnostics.

Prohibited: a single generation confidence as the state. The distribution
comes from out-of-fold probe + report judgements (M3 instruments).

v1 counted "probe ok AND report ok" as an EXPRESSION failure (review MJ-03);
this module now shares the single typing in learning_dynamics. Without the
optional `judgement_correct` instrument the "expression" category cannot be
separated: that mass stays in "utilization" and the result is flagged with
`expression_resolved=False`.
"""
from ..analysis.learning_dynamics import CATEGORIES, candidate_type


def learning_state_distribution(probe_correct, report_correct, label_reliable,
                                judgement_correct=None, prior=None, alpha=1.0):
    """Bayesian-smoothed categorical over candidate states from K judgements.

    probe_correct/report_correct/judgement_correct: lists of bool (one per
    repeated judgement); label_reliable: bool — unreliable labels put all mass
    on "unclassified". `alpha` is the total prior pseudo-count (uniform over
    categories unless `prior` gives a dict).
    """
    if not len(probe_correct) == len(report_correct):
        raise ValueError("probe_correct and report_correct must be aligned")
    if judgement_correct is not None and len(judgement_correct) != len(probe_correct):
        raise ValueError("judgement_correct must be aligned with probe_correct")
    resolved = judgement_correct is not None
    if not label_reliable:
        return {k: (1.0 if k == "unclassified" else 0.0) for k in CATEGORIES} | \
            {"expression_resolved": resolved}
    counts = {k: 0 for k in CATEGORIES}
    for i, (pc, rc) in enumerate(zip(probe_correct, report_correct)):
        jc = None if judgement_correct is None else judgement_correct[i]
        counts[candidate_type(bool(pc), bool(rc), None if jc is None else bool(jc))] += 1
    n = len(probe_correct)
    p0 = prior or {k: 1.0 / len(CATEGORIES) for k in CATEGORIES}
    post = {k: (counts[k] + alpha * p0[k]) / (n + alpha) for k in CATEGORIES}
    return post | {"expression_resolved": resolved, "n_judgements": n}
