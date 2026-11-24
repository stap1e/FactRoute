"""Report text parser: sentences, condition mentions, negation/uncertainty cues.

Rule-based (no LLM), low-confidence by design; outputs feed the fact layer as
sentence-level candidate facts whose polarity/mention_status are auditable.
UNCERTAIN polarity is preserved (never folded into absent).
"""
import re

SENT_SPLIT = re.compile(r"(?<=[.;])\s+(?=[A-Z])|\n+")

NEGATION_CUES = [
    r"\bno\b", r"\bnot\b", r"\bwithout\b", r"\bdenies?\b", r"\bnegative for\b",
    r"\bfree of\b", r"\bclear of\b", r"\bresolved\b", r"\babsen(?:t|ce) of\b",
    r"\bunremarkable\b", r"\bintact\b", r"\brule[sd]? out\b",
]
UNCERTAINTY_CUES = [
    r"cannot be excluded", r"cannot be assessed", r"questionable",
    r"possible\b", r"\bprobable\b", r"\blikely\b", r"\bmay\b", r"\bsuggests?\b",
    r"\bpending\b", r"\bsuspected?\b", r"not excluded", r"unclear",
]

# Per-condition mention patterns (entity-level; laterality handled separately).
CONDITION_PATTERNS = {
    "enlarged_cardiomediastinum": r"cardiomediast(?:inal)?.{0,20}(enlarg|widening)|enlarged cardiomediastinum",
    "cardiomegaly": r"cardiomegaly|cardiac silhouette.{0,20}enlarg|enlarged heart",
    "lung_opacity": r"opacity|opacit(?:y|ies)|infiltrat|opacification",
    "lung_lesion": r"lesion|mass|nodule|nodular",
    "edema": r"edema|congestion",
    "consolidation": r"consolidation",
    "pneumonia": r"pneumonia|pneumonic",
    "atelectasis": r"atelecta(?:sis|tic)|collapse",
    "pneumothorax": r"pneumothorax",
    "pleural_effusion": r"pleural effusion|effusion",
    "pleural_other": r"pleural (thickening|calcification|plaque)",
    "fracture": r"fracture",
    "support_devices": r"catheter|pacemaker|tube|line|lead|prosthes[ei]s|device|clip|hardware",
    "no_finding": r"no acute (cardiopulmonary )?(abnormalit|disease|finding)",
}

LATERALITY_PATTERNS = [
    (r"\bbilateral\b", "bilateral"),
    (r"\bleft\b", "left"),
    (r"\bright\b", "right"),
]

# no_finding is exclusive: a positive elsewhere contradicts it.
EXCLUSIVE_POSITIVE = "no_finding"


def split_sentences(text):
    return [s.strip() for s in SENT_SPLIT.split(text or "") if s.strip()]


def _has(patterns, sent):
    return any(re.search(p, sent, re.I) for p in patterns)


def sentence_polarity(sent):
    """polarity + mention_status for ONE sentence (first matching cue wins)."""
    if _has(UNCERTAINTY_CUES, sent):
        return "uncertain", "mentioned"
    if _has(NEGATION_CUES, sent):
        return "absent", "absent"       # explicitly negated mention
    return "present", "mentioned"


def find_laterality(sent):
    for pat, lat in LATERALITY_PATTERNS:
        if re.search(pat, sent, re.I):
            return lat
    return None


def extract_condition_mentions(sent):
    """[{cond, polarity, mention_status, laterality, span}] for one sentence."""
    out = []
    for cond, pat in CONDITION_PATTERNS.items():
        m = re.search(pat, sent, re.I)
        if m is None:
            continue
        polarity, mention_status = sentence_polarity(sent)
        if cond == EXCLUSIVE_POSITIVE and polarity == "present":
            # "no acute abnormality" style sentences are negations of the rest.
            polarity, mention_status = "absent", "mentioned"
        out.append({
            "cond": cond,
            "polarity": polarity,
            "mention_status": mention_status,
            "laterality": find_laterality(sent),
            "span": list(m.span()),
            "sentence": sent,
        })
    return out


def parse_report(text):
    """All mentions across the report + integrity flags."""
    mentions = []
    for sent in split_sentences(text):
        mentions.extend(extract_condition_mentions(sent))
    flags = {"n_sentences": len(split_sentences(text or "")),
             "empty": not bool((text or "").strip())}
    return mentions, flags
