"""Verifier readout (spec §9.4): constrained next-token option scoring.

The verifier is the generative fact-judgement interface: prompt the model with
image + candidate fact, then read P(option) over the FIRST token of each
verdict word. Pure function so it is testable without the 4B model.
"""
import torch


def option_first_token_ids(tokenizer, options):
    ids = []
    for opt in options:
        toks = tokenizer(opt, add_special_tokens=False).input_ids
        if not toks:
            raise ValueError(f"option '{opt}' produced no tokens")
        ids.append(toks[0])
    return ids


def option_probabilities(next_token_logits, option_ids):
    """Softmax over the option subset of one position's logits.

    next_token_logits: (vocab,) tensor; option_ids: list[int].
    Returns (probs tensor, argmax index).
    """
    logits = next_token_logits.detach().float()
    sel = logits[option_ids]
    probs = torch.softmax(sel, dim=-1)
    return probs, int(probs.argmax())


FACT_OPTIONS = ["YES", "NO", "UNCERTAIN"]
VERDICT_OPTIONS = ["SUPPORTED", "CONTRADICTED", "INSUFFICIENT"]
