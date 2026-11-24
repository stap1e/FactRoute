"""Multitask aggregation (spec §14.4): per-task normalised weighted sum.

Each task loss is already mean-normalised over ITS supervised samples (the
per-task n is recorded); lambda weights come from config. The report-language
loss is ALWAYS kept so fluency supervision survives (spec §14.4 requirement).
A global weight multiplied onto an undecomposed loss is NOT fact routing —
routing belongs to factroute/routing (PLANNED, Phase 4 gate).
"""
import torch


def multitask_loss(task_losses, weights):
    """task_losses: dict task -> (loss tensor, n_samples);
    weights: dict task -> lambda. Returns (total, per-task report dict)."""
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
    if "report" not in task_losses:
        raise ValueError("report loss must always be present (language fluency)")
    return total, report
