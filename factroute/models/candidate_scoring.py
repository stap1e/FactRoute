"""Candidate-answer scoring by conditional sequence log-likelihood (M0, B7).

The v1 readout (`MedGemmaBackbone.predict_fact`) compared the FIRST token of
each option word. "UNCERTAIN" is not one token in the Gemma vocabulary, so that
approximation is biased. Here a candidate answer is scored by the log-likelihood
of its WHOLE token sequence in the assistant turn:

    score(c) = sum_t log p(c_t | prompt, image, context, c_<t)

The pure functions below are model-free (unit-tested with synthetic logits);
`MedGemmaBackbone.score_questions` feeds them real logits.

Conventions (docs/visual_dependency_experiment.md):
  * the candidate tokens are taken from the tokenisation of prompt + candidate
    and must extend the prompt's tokens exactly (the prefix discipline of the
    label masks), so a boundary merge can never shift the scored span;
  * candidates are the exact answer strings the model would emit after the
    generation prompt ("YES", "NO", "UNCERTAIN") — no casing or whitespace
    variants are mixed within one comparison;
  * length handling: the primary score is the TOTAL log-likelihood; the
    per-token mean is reported alongside as a sensitivity variant and the two
    are never mixed inside one comparison;
  * probabilities are the softmax of the total scores over the candidate set.
"""
import torch


def continuation_ids(tokenizer, prompt_text, candidate):
    """Token ids of `candidate` read as a continuation of `prompt_text`."""
    prompt_ids = list(tokenizer(prompt_text, add_special_tokens=False).input_ids)
    full_ids = list(tokenizer(prompt_text + candidate, add_special_tokens=False).input_ids)
    if full_ids[:len(prompt_ids)] != prompt_ids:
        raise ValueError("tokenising prompt + candidate does not extend the prompt tokens; "
                         "the candidate cannot be scored as a pure continuation")
    return full_ids[len(prompt_ids):]


def sequence_log_probs_tensor(logits, ids, prefix_lens, lengths=None):
    """Differentiable version: returns a (B,) float tensor of the same totals."""
    if logits.dim() != 3 or tuple(ids.shape) != tuple(logits.shape[:2]):
        raise ValueError(f"logits {tuple(logits.shape)} and ids {tuple(ids.shape)} do not match")
    B, T = ids.shape
    lengths = [T] * B if lengths is None else [int(x) for x in lengths]
    out = []
    for b in range(B):
        start, end = int(prefix_lens[b]), lengths[b]
        if not 1 <= start < end <= T:
            raise ValueError(f"row {b}: need 1 <= prefix ({start}) < length ({end}) <= {T}")
        targets = ids[b, start:end]
        step_logits = logits[b, start - 1:end - 1].float()        # predicts tokens start..end-1
        log_p = torch.log_softmax(step_logits, dim=-1).gather(1, targets.unsqueeze(1))
        out.append(log_p.sum())
    return torch.stack(out)


def sequence_log_probs(logits, ids, prefix_lens, lengths=None):
    """Total log-likelihood of each row's continuation, as floats.

    logits: (B, T, V) over the right-padded `ids` (B, T); prefix_lens[i] is the
    number of prompt tokens of row i (the continuation is ids[i, prefix:i_end]);
    lengths[i] is the row's token count (default T). Row i scores
    sum log p(ids[i, t] | ids[i, <t]) for t in [prefix_lens[i], lengths[i]).
    Returns a list of floats.
    """
    return sequence_log_probs_tensor(logits, ids, prefix_lens, lengths).detach().tolist()


def normalise_scores(scores, n_tokens, how="sum"):
    """'sum': total log-likelihood; 'mean': per-token (length-normalised)."""
    if how == "sum":
        return [float(s) for s in scores]
    if how == "mean":
        return [float(s) / int(n) for s, n in zip(scores, n_tokens)]
    raise ValueError(f"unknown score normalisation {how!r} (sum | mean)")


def candidate_probabilities(scores):
    """Softmax over candidate scores -> probabilities that sum to 1."""
    if not scores:
        return []
    return torch.softmax(torch.tensor([float(s) for s in scores], dtype=torch.float64),
                         dim=-1).tolist()


__all__ = ["continuation_ids", "sequence_log_probs_tensor", "sequence_log_probs",
           "normalise_scores", "candidate_probabilities"]
