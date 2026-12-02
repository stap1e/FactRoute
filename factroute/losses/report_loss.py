"""Report loss (spec §9.1): shifted CE over ASSISTANT tokens only.

Computed explicitly from logits+labels so the IGNORE_INDEX semantics are
visible and unit-testable (HF's internal loss is equivalent but opaque).
"""
import torch
import torch.nn.functional as F

from ..constants import IGNORE_INDEX


def report_loss(logits, labels):
    """logits (B, T, V); labels (B, T) with IGNORE_INDEX outside the answer."""
    if logits.shape[:2] != labels.shape:
        raise ValueError(f"logits {tuple(logits.shape[:2])} != labels {tuple(labels.shape)}")
    if not (labels != IGNORE_INDEX).any():
        raise ValueError("report loss received an all-masked batch (no assistant tokens)")
    shift_logits = logits[:, :-1].float()
    shift_labels = labels[:, 1:]
    return F.cross_entropy(shift_logits.reshape(-1, shift_logits.size(-1)),
                           shift_labels.reshape(-1), ignore_index=IGNORE_INDEX)


def weighted_report_loss(logits, labels, weights):
    """Evidence-weighted report loss (task E, M2 arm E):

        L_report = - sum_t w_t log p(r_t | I, r_<t) / sum_t w_t

    weights (B, T) aligned with labels: 0 on prompt / padding and on the masked
    target tokens, 1 elsewhere. Equals `report_loss` for all-one weights. Raises
    when no supervised token carries a positive weight (nothing to learn from).
    The masked TEXT stays in the input: later teacher-forced tokens still see it.
    """
    if logits.shape[:2] != labels.shape or weights.shape != labels.shape:
        raise ValueError(f"logits {tuple(logits.shape[:2])}, labels {tuple(labels.shape)} and "
                         f"weights {tuple(weights.shape)} do not align")
    shift_logits = logits[:, :-1].float()
    shift_labels = labels[:, 1:]
    valid = shift_labels != IGNORE_INDEX
    w = weights[:, 1:].float() * valid
    if not (w > 0).any():
        raise ValueError("weighted report loss: every supervised token has weight 0")
    log_p = torch.log_softmax(shift_logits, dim=-1).gather(
        -1, shift_labels.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return -(w * log_p).sum() / w.sum()
