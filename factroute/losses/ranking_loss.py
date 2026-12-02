"""Counterfactual-style ranking loss (task F).

For a matched positive-negative image pair of observation k with

    s_k(I) = log p(YES | I, q_k) - log p(NO | I, q_k)        (sequence log-likelihoods)

the loss is the hinge

    L_CF = max(0, margin - s_k(I_positive) + s_k(I_negative)),

averaged over the pairs of a batch. Only explicit positive / explicit negative
labels enter (data.matched_pairs); uncertain and unknown cells never do. The
scores must arrive WITH their graph (MedGemmaBackbone.answer_scores(grad=True)):
nothing is detached here, so the loss reaches the LoRA weights. A batch without
a pair gives (0.0, 0), never NaN.

Observationally matched studies are not single-variable causal counterfactuals;
the objective encourages a response to the visual difference between the pair,
it does not establish one.
"""
import torch


def decision_margin(scores):
    """s(I) per row of an (n, 2) tensor over (YES, NO)."""
    if scores.dim() != 2 or scores.shape[1] != 2:
        raise ValueError(f"scores must be (n, 2) over (YES, NO); got {tuple(scores.shape)}")
    return scores[:, 0] - scores[:, 1]


def ranking_loss(pos_scores, neg_scores, margin=1.0):
    """Mean hinge over pairs -> (loss, n_pairs). pos_scores / neg_scores: (n, 2)."""
    if pos_scores.shape != neg_scores.shape or pos_scores.shape[0] == 0:
        zero = (pos_scores.sum() + neg_scores.sum()) * 0.0        # connected, finite
        return zero, 0
    if float(margin) <= 0:
        raise ValueError(f"margin must be positive (got {margin})")
    per_pair = torch.clamp(float(margin) - decision_margin(pos_scores) + decision_margin(neg_scores),
                           min=0.0)
    return per_pair.mean(), int(per_pair.shape[0])


def ranking_accuracy(pos_scores, neg_scores):
    """Fraction of pairs whose positive image scores above its negative (no grad)."""
    if pos_scores.shape[0] == 0:
        return None
    return float((decision_margin(pos_scores) > decision_margin(neg_scores))
                 .detach().float().mean())


__all__ = ["decision_margin", "ranking_loss", "ranking_accuracy"]
