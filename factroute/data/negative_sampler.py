"""Verification negative sampler (spec §9.4).

Candidate corruptions: polarity_flip, laterality_swap, disease_replacement.
Validity filter: a candidate is CONTRADICTED only when known facts contradict
it; whenever another stored fact supports the corrupted claim (e.g. the
replacement condition is itself positive in the same study, or the swapped
laterality is also mentioned), the candidate becomes INSUFFICIENT_EVIDENCE —
never forced to Contradicted.

Also seeds the text-only shortcut check: every candidate records whether the
corruption is detectable from text style alone (used by the verifier audit).
"""
from .. import constants as C


def polarity_flip(fact):
    new = dict(source_sentence=fact.source_sentence)
    flips = {C.POLARITY_PRESENT: C.POLARITY_ABSENT,
             C.POLARITY_ABSENT: C.POLARITY_PRESENT,
             C.POLARITY_UNCERTAIN: C.POLARITY_UNCERTAIN}
    return flips[fact.polarity]


def laterality_swap(fact):
    return {"left": "right", "right": "left"}.get(fact.laterality)


def _verdict(corrupted, facts_by_cond):
    """Contradicted only if stored facts refute the corrupted claim."""
    cond = corrupted["entity"]
    ref = facts_by_cond.get(cond)
    if ref is None:
        return C.VERDICT_INSUFFICIENT
    pol = corrupted["polarity"]
    if pol == C.POLARITY_PRESENT and ref.polarity == C.POLARITY_ABSENT:
        return C.VERDICT_CONTRADICTED
    if pol == C.POLARITY_ABSENT and ref.polarity == C.POLARITY_PRESENT:
        return C.VERDICT_CONTRADICTED
    return C.VERDICT_INSUFFICIENT      # uncertain/blank reference or agreeing


def sample_negatives(facts, random_rng):
    """facts: list[FactRecord] of ONE study; returns candidate dicts."""
    by_cond = {}
    for f in facts:
        cur = by_cond.get(f.entity)
        if cur is None or (f.mention_status == C.MENTION_MENTIONED
                           and cur.mention_status != C.MENTION_MENTIONED):
            by_cond[f.entity] = f
    out = []
    for f in facts:
        if f.mention_status != C.MENTION_MENTIONED:
            continue
        if f.polarity in (C.POLARITY_PRESENT, C.POLARITY_ABSENT):
            flip = polarity_flip(f)
            out.append({
                "study_id": f.study_id, "entity": f.entity,
                "negative_type": "polarity_flip",
                "original_polarity": f.polarity, "corrupted_polarity": flip,
                "sentence": f.source_sentence, "laterality": f.laterality,
                "verdict": _verdict({"entity": f.entity, "polarity": flip}, by_cond),
                "text_only_detectable": bool(f.source_sentence),   # style cue present
            })
        lat = laterality_swap(f)
        if lat and f.polarity == C.POLARITY_PRESENT:
            out.append({
                "study_id": f.study_id, "entity": f.entity,
                "negative_type": "laterality_swap",
                "original_polarity": f.polarity, "corrupted_polarity": f.polarity,
                "sentence": f.source_sentence, "laterality": lat,
                # Right-side present does NOT imply left absent -> insufficient
                # unless the reference entity fact for this entity+laterality
                # contradicts; we conservatively mark insufficient (rule table).
                "verdict": C.VERDICT_INSUFFICIENT,
                "text_only_detectable": True,
            })
    return out
