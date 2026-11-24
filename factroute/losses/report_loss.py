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
