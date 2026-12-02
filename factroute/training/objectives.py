"""Stream objectives that are not a single token-CE forward (tasks F and B3).

`rank_objective`  a `rank_cf` batch: both images of every pair are scored with
                  the graph kept and the hinge of losses.ranking_loss is returned
`align_objective` an `align` batch (a group of studies): image-only embeddings
                  against the fixed statement vocabulary, both from the same
                  language model, with truth-aware positive / forbidden masks

Each stream is measured in isolation by scripts/check_objectives.py — a
non-zero total gradient never stands in for an auxiliary objective.
"""
import torch

from ..losses.alignment_loss import info_nce_loss
from ..losses.ranking_loss import ranking_loss


def rank_objective(backbone, batch, margin=1.0):
    """(loss, n_pairs) of one ranking batch."""
    pos = backbone.answer_scores(batch["questions"], batch["pos_images"], grad=True)
    neg = backbone.answer_scores(batch["questions"], batch["neg_images"], grad=True)
    return ranking_loss(pos, neg, margin=margin)


def align_objective(backbone, batch):
    """(loss, effective negative count) of one alignment batch."""
    from ..data.alignment import VOCAB, TRUE, UNKNOWN
    truth = batch["truth"]
    n_rows = sum(len(rows) for rows in truth)
    img = torch.cat([backbone.pooled_embeddings(images=imgs) for imgs in batch["images_list"]])
    txt = backbone.pooled_embeddings(texts=[text for _, _, text in VOCAB])
    loss, stats = info_nce_loss(img, txt,
                                positive_mask=torch.as_tensor(truth, device=img.device) == TRUE,
                                forbid_mask=torch.as_tensor(truth, device=img.device) == UNKNOWN)
    return loss, stats["effective_negative_count"]


__all__ = ["rank_objective", "align_objective"]
