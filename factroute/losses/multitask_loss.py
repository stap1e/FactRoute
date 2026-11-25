"""Multitask aggregation (spec §14.4): per-task normalised weighted sum.

Each task loss is already mean-normalised over ITS supervised samples (the
per-task n is recorded); lambda weights come from config. The report-language
loss is ALWAYS kept with a POSITIVE weight so fluency supervision survives
(spec §14.4 requirement). A global weight multiplied onto an undecomposed loss
is NOT fact routing — routing belongs to factroute/routing (PLANNED, Phase 4
gate).
"""


def multitask_loss(task_losses, weights):
    """task_losses: dict task -> (loss tensor, n_samples);
    weights: dict task -> lambda. Returns (total, per-task report dict)."""
    if "report" not in task_losses or task_losses["report"][0] is None:
        raise ValueError("multitask_loss needs a report loss (language fluency)")
    lam_report = float(weights.get("report", 0.0))
    if not lam_report > 0:
        raise ValueError("the report loss must keep a positive weight "
                         f"(got lambda_report={lam_report})")
    report = {}
    total = None
    for task, (loss, n) in task_losses.items():
        if loss is None:
            continue
        lam = float(weights.get(task, 0.0))
        contrib = lam * loss
        report[task] = {"loss": float(loss.detach()), "n": int(n), "lambda": lam}
        total = contrib if total is None else total + contrib
    if total is None:
        raise ValueError("multitask_loss received no losses")
    return total, report
