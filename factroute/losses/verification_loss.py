"""Verification loss (spec §9.4): 3-class CE over verdicts.

Unknown/Insufficient is a first-class class (never forced to Contradicted).
"""
import torch
import torch.nn.functional as F


def verification_loss(logits, verdict_ids):
    """logits (B, 3) over {supported, contradicted, insufficient}; verdict_ids
    (B,) long. Returns (loss, n)."""
    if logits.shape[0] == 0:
        return torch.zeros((), requires_grad=logits.requires_grad), 0
    return F.cross_entropy(logits.float(), verdict_ids), int(logits.shape[0])
