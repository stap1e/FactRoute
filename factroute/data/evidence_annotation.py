"""Evidence annotation (H1): which facts CAN the model's inputs support?

Deterministic rule table — no learned scorer, Unknown-preserving:
  * required_evidence: current_image for the 14 categorical observations
    (a present-image judgement in principle); prior_image when the sentence is
    temporal (progression/resolution/comparison); clinical_context for
    history/indication-dependent statements; unknown otherwise.
  * evidence_availability: available ONLY for current_image requirements in
    this project's protocol (report_protocol=findings, no prior image, no
    clinical context in the manifests). Everything else -> unavailable/unknown.
  * evidence_sufficiency stays UNKNOWN: rules measure availability, never
    image identifiability (spec §10 — no fabricated sufficiency labels).

This measures evidence AVAILABILITY (M1), not real identifiability.
"""
import re

from .. import constants as C

TEMPORAL_PATTERNS = [
    r"\b(?:interval )?(?:increase|decrease|worsen|improve|progress|resolve|enlarge|reduce)",
    r"\bcompared to\b", r"\bsince\b", r"\bnew\b", r"\bpersistent\b", r"\bunchanged\b",
    r"\bevolution\b", r"\bpreviously\b", r"\bnow\b",
]
CONTEXT_PATTERNS = [r"\bhistory of\b", r"\bknown\b", r"\bstatus post\b", r"\bprior\b"]

# Default evidence requirement per condition (all image-side observations).
CONDITION_EVIDENCE = {c: C.REQUIRED_EVIDENCE_CURRENT_IMAGE for c in C.CONDITIONS}


def required_evidence(sentence, cond):
    """Rule: temporal/context cues in the SOURCE SENTENCE override the default."""
    if re.search(TEMPORAL_PATTERNS[0], sentence, re.I) or any(
            re.search(p, sentence, re.I) for p in TEMPORAL_PATTERNS[1:]):
        return C.REQUIRED_EVIDENCE_PRIOR_IMAGE
    if any(re.search(p, sentence, re.I) for p in CONTEXT_PATTERNS):
        return C.REQUIRED_EVIDENCE_CLINICAL_CONTEXT
    return CONDITION_EVIDENCE.get(cond, C.REQUIRED_EVIDENCE_UNKNOWN)


def annotate_fact(fact, has_comparison=False, has_prior_image=False):
    """Fill required_evidence-derived availability on a FactRecord (in place).

    Protocol facts: findings-only generation from current image(s) —
      current_image      -> available
      prior_image        -> available iff has_prior_image else unavailable
      clinical_context   -> available iff context fields non-empty (we have none
                            in this protocol) else unavailable
      joint / unknown    -> unknown
    """
    req = fact.required_evidence
    if req == C.REQUIRED_EVIDENCE_CURRENT_IMAGE:
        fact.evidence_availability = C.EVIDENCE_AVAILABLE
    elif req == C.REQUIRED_EVIDENCE_PRIOR_IMAGE:
        fact.evidence_availability = (C.EVIDENCE_AVAILABLE if has_prior_image
                                      else C.EVIDENCE_UNAVAILABLE)
    elif req == C.REQUIRED_EVIDENCE_CLINICAL_CONTEXT:
        fact.evidence_availability = C.EVIDENCE_UNAVAILABLE   # no context protocol
    else:
        fact.evidence_availability = C.EVIDENCE_UNKNOWN
    fact.evidence_sufficiency = C.EVIDENCE_UNKNOWN            # never claimed
    return fact


def set_required_evidence(fact, sentence):
    fact.required_evidence = required_evidence(sentence, fact.entity)
    return fact
