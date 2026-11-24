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

# CheXpert label semantics as stored in the source annotation.json floats:
# 1.0 positive, 0.0 negative, NaN = blank/not mentioned. (Uncertain is folded
# into NaN at the source; see docs/data_protocol.md for the convention audit.)
LABEL_POSITIVE = 1.0
LABEL_NEGATIVE = 0.0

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
