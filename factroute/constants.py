"""Project-wide constants. Machine paths live ONLY in configs/paths.yaml."""

# The 14 CheXbert/CheXpert observation categories (canonical order everywhere).
CONDITIONS = [
    "enlarged_cardiomediastinum",
    "cardiomegaly",
    "lung_opacity",
    "lung_lesion",
    "edema",
    "consolidation",
    "pneumonia",
    "atelectasis",
    "pneumothorax",
    "pleural_effusion",
    "pleural_other",
    "fracture",
    "support_devices",
    "no_finding",
]

# CheXpert-labeler values as stored in the source annotation.json, verified on
# the raw files (independent review CR-03): MIMIC-CXR carries {1.0, 0.0, -1.0}
# and IU X-Ray {1.0, 0.0}; neither file contains a NaN cell.
#   1.0   positive
#   0.0   negative OR not mentioned — the source folds "blank" into 0.0, so the
#         two cannot be separated; supervising 0.0 as NO adopts "blank = negative"
#  -1.0   uncertain (the labeler saw a hedged mention); NEVER folded into absent
#   None  unknown (no label); never supervised as a verdict
LABEL_POSITIVE = 1.0
LABEL_NEGATIVE = 0.0
LABEL_UNCERTAIN = -1.0
LABEL_VALUES = (LABEL_POSITIVE, LABEL_NEGATIVE, LABEL_UNCERTAIN)
LABEL_STATES = {LABEL_POSITIVE: "positive", LABEL_NEGATIVE: "negative",
                LABEL_UNCERTAIN: "uncertain"}


def label_state(value):
    """Stored label -> 'positive' | 'negative' | 'uncertain' | None (unknown).

    Raises on any value outside the verified domain, so a new source with a
    different label convention fails loudly instead of being mis-labelled.
    """
    if value is None or (isinstance(value, float) and value != value):
        return None
    if value not in LABEL_STATES:
        raise ValueError(f"label {value!r} is not a stored CheXpert value "
                         f"{LABEL_VALUES}; audit the source convention first")
    return LABEL_STATES[value]

# Fact polarity / mention states (H1 machinery) — UNMENTIONED != ABSENT.
POLARITY_PRESENT = "present"
POLARITY_ABSENT = "absent"
POLARITY_UNCERTAIN = "uncertain"
MENTION_MENTIONED = "mentioned"
MENTION_ABSENT = "absent"        # explicitly negated in the report
MENTION_UNMENTIONED = "unmentioned"

# Evidence states (H1) — three-valued, Unknown-preserving.
EVIDENCE_AVAILABLE = "available"
EVIDENCE_UNAVAILABLE = "unavailable"
EVIDENCE_UNKNOWN = "unknown"

REQUIRED_EVIDENCE_CURRENT_IMAGE = "current_image"
REQUIRED_EVIDENCE_PRIOR_IMAGE = "prior_image"
REQUIRED_EVIDENCE_CLINICAL_CONTEXT = "clinical_context"
REQUIRED_EVIDENCE_JOINT = "joint"
REQUIRED_EVIDENCE_UNKNOWN = "unknown"

# Verification verdicts (9.4).
VERDICT_SUPPORTED = "supported"
VERDICT_CONTRADICTED = "contradicted"
VERDICT_INSUFFICIENT = "insufficient_evidence"

# MedGemma (Gemma3) token facts, verified on transformers 5.8.0:
# the chat template emits <bos>, so every tokenisation uses
# add_special_tokens=False; generation stops on BOTH tokens below.
GEMMA_EOS_TOKEN_IDS = [1, 106]   # <eos>, <end_of_turn>
IGNORE_INDEX = -100              # loss mask for prompt / padding / image tokens
