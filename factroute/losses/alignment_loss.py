"""Image-fact alignment loss (spec §9.3): InfoNCE with honest negatives.

  * multi-positive support (a fact text may align to several images and vice
    versa) via an explicit positive mask;
  * same-study pairs are NEVER negatives (mask passed by the caller);
  * gradient accumulation does NOT enlarge the contrastive batch — the loss
    records the EFFECTIVE negative count; a micro-batch of 1 (or with no usable
    pair) returns 0 with negative_count=0 instead of fabricating negatives;
  * rows without any positive carry no loss (v1 returned NaN when such a row
    was also fully forbidden: -inf minus -inf).

UNDER base.yaml (per_device_batch_size=1) this loss is identically ZERO: the
align arm then equals the report arm (review CR-09). MultitaskTrainer refuses
an align loader with batch size < 2.

Leakage audit: the text side must be fact-only embeddings produced without the
image; the caller owns that (no text encoder lives in this repo yet).
"""
import torch


def info_nce_loss(img_emb, txt_emb, positive_mask=None, forbid_mask=None,
                  tau=0.07, warn=True):
    """img_emb (N, D), txt_emb (M, D), both L2-normalised (N and M may differ:
    B3 aligns a group of images against a fixed statement vocabulary).

    positive_mask (N, M) bool: allowed pairs (default: the diagonal, N == M).
    forbid_mask   (N, M) bool: pairs excluded as negatives (same study, or a
    statement whose truth is UNKNOWN for that image).
    Returns (loss, stats dict incl. effective_negative_count).
    """
    if img_emb.dim() != 2 or img_emb.shape[1] != txt_emb.shape[1]:
        raise ValueError(f"img_emb {tuple(img_emb.shape)} and txt_emb {tuple(txt_emb.shape)} "
                         "must share the feature dimension")
    N, M = img_emb.shape[0], txt_emb.shape[0]
    if positive_mask is None:
        if N != M:
            raise ValueError("without a positive mask the batches must be square")
        positive_mask = torch.eye(N, dtype=torch.bool, device=img_emb.device)
    positive_mask = positive_mask.bool()
    stats = {"batch": N, "statements": M}
    if M < 2 or not positive_mask.any():
        if warn:
            stats["warning"] = ("micro-batch has no usable in-batch negatives; "
                                "InfoNCE returns 0 (gradient accumulation does "
                                "NOT create negatives)")
        stats["effective_negative_count"] = 0
        stats["rows_used"] = 0
        return torch.zeros((), requires_grad=img_emb.requires_grad), stats
    sim = img_emb @ txt_emb.T / tau
    if forbid_mask is not None:
        sim = sim.masked_fill(forbid_mask.bool() & ~positive_mask, float("-inf"))
    rows = positive_mask.any(dim=1)                 # a row without a positive has no loss
    sim, positive_mask = sim[rows], positive_mask[rows]
    # multi-positive: -mean over positives of log-softmax. Non-positive entries are
    # zeroed BEFORE summing: a forbidden pair is -inf in log_prob and -inf * 0 is NaN.
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    n_pos = positive_mask.sum(dim=1).clamp(min=1)
    loss = -(log_prob.masked_fill(~positive_mask, 0.0)).sum(dim=1).div(n_pos).mean()
    stats["effective_negative_count"] = int((torch.isfinite(sim).sum(dim=1) - n_pos).min())
    stats["rows_used"] = int(rows.sum())
    return loss, stats
