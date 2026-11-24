"""Fact loss (spec §9.2): masked categorical CE; all-zero mask -> 0.0."""
import torch

from ..models.fact_head import masked_classification_loss


def fact_loss(logits, labels, mask):
    """Thin wrapper kept as its own module so multitask weighting can record
    per-task effective sample counts uniformly."""
    loss, n = masked_classification_loss(logits, labels, mask)
    return loss, n
