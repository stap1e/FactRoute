"""Claim text rendering for the verification task (spec §9.4).

A claim must ASSERT the polarity it is labelled with. v1 (independent review
CR-05) always rendered "The X-ray shows X", whatever the corrupted polarity,
so a claim labelled CONTRADICTED read as a statement the report supports.
"""
from .. import constants as C

# Condition -> noun phrase used in questions and claims (canonical order in constants).
SUBJECTS = {
    "enlarged_cardiomediastinum": "an enlarged cardiomediastinum",
    "cardiomegaly": "cardiomegaly",
    "lung_opacity": "a lung opacity",
    "lung_lesion": "a lung lesion",
    "edema": "pulmonary edema",
    "consolidation": "a consolidation",
    "pneumonia": "pneumonia",
    "atelectasis": "an atelectasis",
    "pneumothorax": "a pneumothorax",
    "pleural_effusion": "a pleural effusion",
    "pleural_other": "another pleural abnormality",
    "fracture": "a fracture",
    "support_devices": "a support device",
    "no_finding": "no acute abnormality",
}


def bare_subject(entity):
    """Noun phrase without a leading article, for negated statements."""
    s = SUBJECTS[entity]
    for art in ("another ", "an ", "a "):
        if s.startswith(art):
            return ("other " + s[len(art):]) if art == "another " else s[len(art):]
    return s


def claim_prompt(body):
    """Full user prompt for one claim body."""
    return (body + ". Is this claim SUPPORTED, CONTRADICTED, or INSUFFICIENT "
            "based on the image?")


def historical_body(entity):
    """A claim about CHANGE: it needs a prior image, which the input never
    contains, so its truth cannot be decided from this image (B4)."""
    return f"The {bare_subject(entity)} has improved compared with the prior examination"


def render_claim(entity, polarity, laterality=None):
    """Full user prompt for one verification instance.

    polarity must be definite (present/absent): an UNCERTAIN claim is never
    rendered (a hedged claim has no truth value to support or contradict).
    """
    if polarity not in (C.POLARITY_PRESENT, C.POLARITY_ABSENT):
        raise ValueError(f"cannot render a claim with polarity {polarity!r}")
    if entity not in SUBJECTS:
        raise KeyError(f"no claim wording for entity {entity!r}")
    where = f" on the {laterality}" if laterality in ("left", "right") else ""
    if entity == "no_finding":
        body = ("The X-ray shows no acute abnormality" if polarity == C.POLARITY_PRESENT
                else "The X-ray shows an acute abnormality")
    elif polarity == C.POLARITY_PRESENT:
        body = f"The X-ray shows {SUBJECTS[entity]}{where}"
    else:
        body = f"There is no {bare_subject(entity)}{where}"
    return claim_prompt(body)
