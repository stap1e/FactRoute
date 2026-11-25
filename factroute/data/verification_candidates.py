"""Verification candidate construction (spec §9.4).

For ONE study, turn its report-mention facts into (claim, verdict) candidates.
v1 (independent review CR-05; then named negative_sampler.py) produced only
corrupted claims, never rendered the corrupted polarity into the claim text
(every CONTRADICTED claim was the POSITIVE statement of a finding the report
supports), skipped negated mentions and had zero SUPPORTED examples. This
module builds all three verdict classes:

  supported              the claim asserts what a definite reference fact says
  contradicted           the claim asserts the opposite of a definite reference fact
  insufficient_evidence  the reference cannot decide: a hedged mention ("possible
                         effusion"), a swapped laterality, or no reference fact

Honesty rules
  * Verdicts are REFERENCE-REPORT agreement (rule-parsed), never image truth,
    and inherit the parser's limited validity (see report_parser).
  * A hedged or missing reference is INSUFFICIENT — never forced to Contradicted.
  * Right-side present does not imply left-side absent: a swapped laterality is
    decided only by a same-side reference fact, else INSUFFICIENT.
  * Claims are templated, so a claim's TEXT alone does not reveal its verdict.
    `text_shortcut_audit` quantifies the residual text-only ceiling and must be
    reported next to any verifier result.
"""
from .. import constants as C

DEFINITE = (C.POLARITY_PRESENT, C.POLARITY_ABSENT)
OPPOSITE = {C.POLARITY_PRESENT: C.POLARITY_ABSENT, C.POLARITY_ABSENT: C.POLARITY_PRESENT}
SWAP = {"left": "right", "right": "left"}


def polarity_flip(fact):
    """Opposite definite polarity; UNCERTAIN stays UNCERTAIN (not flippable)."""
    return OPPOSITE.get(fact.polarity, C.POLARITY_UNCERTAIN)


def laterality_swap(fact):
    """left <-> right; None for bilateral / unlateralised facts."""
    return SWAP.get(fact.laterality)


def _definite(facts, entity, laterality):
    return [f for f in facts if f.entity == entity and f.polarity in DEFINITE
            and f.laterality == laterality]


def reference_polarity(facts, entity, laterality=None):
    """What the reference report definitely says about `entity` (optionally one
    side): 'present' | 'absent', or None when it cannot decide.

    Same-side facts decide first. Otherwise only an UNILATERAL statement about
    the entity decides: a lateralised fact never decides another side
    (right-side present does not imply left-side absent). When several facts
    qualify, any PRESENT one wins (the entity is present somewhere).
    """
    same = _definite(facts, entity, laterality)
    if not same and laterality is not None:
        same = _definite(facts, entity, None)
    if not same:
        return None
    if any(f.polarity == C.POLARITY_PRESENT for f in same):
        return C.POLARITY_PRESENT
    return C.POLARITY_ABSENT


def verdict_for(claim_polarity, ref_polarity):
    """Supported / contradicted only against a DEFINITE reference; else insufficient."""
    if ref_polarity not in DEFINITE:
        return C.VERDICT_INSUFFICIENT
    return (C.VERDICT_SUPPORTED if claim_polarity == ref_polarity
            else C.VERDICT_CONTRADICTED)


def build_verification_candidates(facts):
    """facts: list[FactRecord] of ONE study -> list of candidate dicts.

    Per DEFINITE mention: the true claim (SUPPORTED) and the flipped claim
    (CONTRADICTED). Per HEDGED mention: both definite claims (INSUFFICIENT).
    Per left/right DEFINITE mention: the swapped-side claim.
    """
    out = []
    for f in facts:
        if f.mention_status not in (C.MENTION_MENTIONED, C.MENTION_ABSENT):
            continue
        base = {"study_id": f.study_id, "entity": f.entity, "sentence": f.source_sentence,
                "original_polarity": f.polarity, "original_laterality": f.laterality}
        if f.polarity == C.POLARITY_UNCERTAIN:
            for pol in DEFINITE:                       # hedged reference: undecided
                out.append({**base, "candidate_type": "hedged_reference",
                            "claim_polarity": pol, "laterality": f.laterality,
                            "verdict": verdict_for(pol, None)})
            continue
        out.append({**base, "candidate_type": "true_claim", "claim_polarity": f.polarity,
                    "laterality": f.laterality,
                    "verdict": verdict_for(f.polarity, f.polarity)})
        flip = polarity_flip(f)
        out.append({**base, "candidate_type": "polarity_flip", "claim_polarity": flip,
                    "laterality": f.laterality,
                    "verdict": verdict_for(flip, f.polarity)})
        swapped = laterality_swap(f)
        if swapped:
            out.append({**base, "candidate_type": "laterality_swap",
                        "claim_polarity": f.polarity, "laterality": swapped,
                        "verdict": verdict_for(
                            f.polarity, reference_polarity(facts, f.entity, swapped))})
    return out


def text_shortcut_audit(instances):
    """Ceiling accuracy of a verifier that reads the claim TEXT but not the image.

    instances: verification instances from pair_builder.build_instances. The
    best text-only rule predicts, per claim text, its majority verdict; 1.0 means
    the labels are fully predictable without the image. A trained verifier that
    only reaches this ceiling has learned the shortcut, not the task.
    """
    if not instances:
        return {"n_instances": 0, "text_only_accuracy_ceiling": None,
                "majority_verdict_rate": None, "note": "no verification instances"}
    by_claim, total = {}, {}
    for inst in instances:
        by_claim.setdefault(inst["claim"], {}).setdefault(inst["verdict"], 0)
        by_claim[inst["claim"]][inst["verdict"]] += 1
        total[inst["verdict"]] = total.get(inst["verdict"], 0) + 1
    n = len(instances)
    ceiling = sum(max(c.values()) for c in by_claim.values()) / n
    return {"n_instances": n, "n_distinct_claims": len(by_claim),
            "verdict_counts": dict(sorted(total.items())),
            "text_only_accuracy_ceiling": round(ceiling, 4),
            "majority_verdict_rate": round(max(total.values()) / n, 4),
            "note": "text_only_accuracy_ceiling is the best a text-only model can "
                    "do; an image verifier must beat it to show image use"}
