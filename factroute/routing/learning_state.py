"""Learning state (spec §14.1): p(s | i, f) as a DISTRIBUTION over
{acquisition, utilization, expression, unclassified} + diagnostics.

Prohibited: a single generation confidence as the state. The distribution
comes from out-of-fold probe + report judgements (M3 instruments)."""


def learning_state_distribution(probe_correct, report_correct, label_reliable,
                                prior=(0.25, 0.25, 0.25, 0.25), alpha=1.0):
    """Bayesian-smoothed categorical over candidate states from K judgements.

    probe_correct/report_correct: lists of bool (one per repeated judgement);
    label_reliable: bool — unreliable labels yield the unclassified mass.
    """
    import math
    if not label_reliable:
        cats = {"acquisition": 0.0, "utilization": 0.0, "expression": 0.0,
                "unclassified": 1.0}
        return cats
    n = len(probe_correct)
    counts = {"acquisition": 0, "utilization": 0, "expression": 0}
    for pc, rc in zip(probe_correct, report_correct):
        if pc and rc:
            counts["expression"] += 1    # probe ok but report wrong -> expression
        elif pc and not rc:
            counts["utilization"] += 1
        elif not pc and not rc:
            counts["acquisition"] += 1
        # probe wrong + report right -> shortcut bucket folded into unclassified
    uncls = max(0, n - sum(counts.values()))
    post = {}
    keys = ["acquisition", "utilization", "expression", "unclassified"]
    obs = [counts["acquisition"], counts["utilization"], counts["expression"], uncls]
    _ = math
    for k, c, p0 in zip(keys, obs, prior):
        post[k] = (c + alpha * p0) / (n + alpha)
    return post
