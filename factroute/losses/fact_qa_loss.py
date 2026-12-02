"""Fact-QA loss (task D): token CE over the ANSWER tokens of a fact-QA instance.

Same arithmetic as losses.report_loss (shifted CE over supervised tokens, mean
per supervised token), with two differences that matter for multitask code:
an all-masked batch gives (0.0, n=0) instead of an error, and the number of
supervised tokens is returned so the normalisation denominator is on record.
"""
import torch.nn.functional as F

from ..constants import IGNORE_INDEX


def fact_qa_loss(logits, labels):
    """logits (B, T, V); labels (B, T) with IGNORE_INDEX outside the answer.

    Returns (loss, n_tokens): the mean CE over the supervised tokens, or
    (0.0, 0) for a batch without any supervised token.
    """
    if logits.shape[:2] != labels.shape:
        raise ValueError(f"logits {tuple(logits.shape[:2])} != labels {tuple(labels.shape)}")
    n = int((labels != IGNORE_INDEX).sum())
    if n == 0:
        # connected to the graph, so a caller's backward() is safe and yields zero grads
        return logits.sum() * 0.0, 0
    shift_logits = logits[:, :-1].float()
    shift_labels = labels[:, 1:]
    loss = F.cross_entropy(shift_logits.reshape(-1, shift_logits.size(-1)),
                           shift_labels.reshape(-1), ignore_index=IGNORE_INDEX)
    return loss, n
