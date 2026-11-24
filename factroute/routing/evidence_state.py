"""Evidence state (spec §14.1): three-valued, Unknown-preserving schema.

An evidence gate must NOT equate low confidence with missing evidence, and
must not let the model dodge supervision by lowering its evidence score —
that check is the caller's (router tests enforce non-negativity + fallback).
"""


def evidence_state(fact, available_inputs=("current_image",)):
    """Return one of: current_image_available, clinical_available,
    prior_available, unavailable, unknown."""
    req = fact.required_evidence
    avail = fact.evidence_availability
    if avail == "unknown":
        return "unknown"
    if req == "current_image":
        return "current_image_available" if "current_image" in available_inputs else "unavailable"
    if req == "clinical_context":
        return "clinical_available" if "clinical_context" in available_inputs else "unavailable"
    if req == "prior_image":
        return "prior_available" if "prior_image" in available_inputs else "unavailable"
    return "unavailable"


def gate_supervision(fact, state):
    """Deterministic evidence gate (offline rules only, spec §14.3):
    facts whose evidence is unavailable are masked out of DETERMINISTIC
    supervision but never deleted silently — the mask is reported."""
    if state in ("unavailable",):
        return {"supervise": False, "state": state,
                "reason": "required evidence not among available inputs"}
    if state == "unknown":
        return {"supervise": True, "state": state,
                "reason": "unknown evidence is kept as uncertain supervision "
                          "(never dropped by a confidence score)"}
    return {"supervise": True, "state": state, "reason": "evidence available"}
