"""Image-fact alignment loss (spec §9.3): InfoNCE with honest negatives.

  * multi-positive support (a fact text may align to several images and vice
    versa) via an explicit positive mask;
  * same-study pairs are NEVER negatives (mask passed by the caller);
  * gradient accumulation does NOT enlarge the contrastive batch — the loss
    records the EFFECTIVE negative count; micro-batch of 1 positive-negative
    pair returns 0 with negative_count=0 (no fake in-batch negatives).

Note (leakage audit): if fact text embeds are conditioned on the exact fact
query, the text side may leak the answer — the caller must use fact-only
texts and this is asserted in tests.
"""
import torch
import torch.nn.functional as F


def info_nce_loss(img_emb, txt_emb, positive_mask=None, forbid_mask=None,
                  tau=0.07, warn=True):
    """img_emb (B, D), txt_emb (B, D), both L2-normalised.

    positive_mask (B, B) bool: allowed pairs (default: diagonal).
    forbid_mask   (B, B) bool: pairs excluded as negatives (same study).
    Returns (loss, stats dict incl. effective_negative_count).
    """
    B = img_emb.shape[0]
    if positive_mask is None:
        positive_mask = torch.eye(B, dtype=torch.bool, device=img_emb.device)
    positive_mask = positive_mask.bool()
    stats = {"batch": B}
    if B < 2 or not positive_mask.any():
        if warn:
            stats["warning"] = ("micro-batch has no usable in-batch negatives; "
                                "InfoNCE returns 0 (gradient accumulation does "
                                "NOT create negatives)")
        stats["effective_negative_count"] = 0
        return torch.zeros((), requires_grad=img_emb.requires_grad), stats
    sim = img_emb @ txt_emb.T / tau
    if forbid_mask is not None:
        forbid = forbid_mask.bool() & ~positive_mask
        sim = sim.masked_fill(forbid, float("-inf"))
    # multi-positive: -mean over positives of log-softmax
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    n_pos = positive_mask.sum(dim=1).clamp(min=1)
    loss = -(log_prob * positive_mask).sum(dim=1).div(n_pos).mean()
    stats["effective_negative_count"] = int((torch.isfinite(sim).sum(dim=1) - n_pos).min())
    return loss, stats
