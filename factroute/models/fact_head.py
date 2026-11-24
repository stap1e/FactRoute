"""Fact head (spec §9.2): masked categorical classification on pooled features.

14 conditions x {present, absent, uncertain} with a per-cell mask; the mask
carries which cells are SUPERVISED (blank/unmentioned cells excluded). An
all-zero mask must return loss 0.0 — checked and flagged, never NaN.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

N_CONDITIONS = 14
N_CLASSES = 3   # 0=present 1=absent 2=uncertain


class FactHead(nn.Module):
    def __init__(self, in_dim, hidden=None):
        super().__init__()
        if hidden:
            self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(),
                                     nn.Linear(hidden, N_CONDITIONS * N_CLASSES))
        else:
            self.net = nn.Linear(in_dim, N_CONDITIONS * N_CLASSES)

    def forward(self, pooled):
        return self.net(pooled).view(-1, N_CONDITIONS, N_CLASSES)


def masked_classification_loss(logits, labels, mask):
    """Mean CE over supervised cells; (0.0, n=0) when the mask is empty.

    logits (B, 14, 3); labels (B, 14) in {0,1,2} (ignored where mask=0);
    mask (B, 14) bool.
    """
    mask = mask.bool()
    n = int(mask.sum())
    if n == 0:
        return torch.zeros((), requires_grad=logits.requires_grad), 0
    ce = F.cross_entropy(
        logits[mask], labels[mask], reduction="mean")
    return ce, n
