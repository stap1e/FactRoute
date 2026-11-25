"""Report text parser: sentences, condition mentions, negation/uncertainty cues.

Rule-based (no LLM), low-confidence by design; outputs feed the fact layer as
sentence-level candidate facts whose polarity/mention_status are auditable.
UNCERTAIN polarity is preserved (never folded into absent).

Validity (independent review, docs/independent_code_review.md CR-04): against
the stored CheXpert-labeler positives on 4,000 MIMIC train reports, the parser's
PRESENT mentions reach P=0.56 / R=0.49. It is a coarse instrument; numbers it
produces (M1) must be reported with that caveat.

PARSER_VERSION must be bumped whenever any rule below changes: the fact cache
is keyed on it (factroute.data.fact_extractor).
"""
import re

PARSER_VERSION = "v2"

# A sentence ends at [.;] followed by a capital letter, or at a blank line.
SENT_SPLIT = re.compile(r"(?<=[.;])\s+(?=[A-Z])")
PARAGRAPH_SPLIT = re.compile(r"\n\s*\n")
HARD_WRAP = re.compile(r"\s*\n\s*")

NEGATION_CUES = [
    r"\bno\b", r"\bnot\b", r"\bwithout\b", r"\bdenies?\b", r"\bnegative for\b",
    r"\bfree of\b", r"\bclear of\b", r"\bresolved\b", r"\babsen(?:t|ce) of\b",
    r"\bunremarkable\b", r"\bintact\b", r"\brule[sd]? out\b",
]
# Checked BEFORE negation: "cannot be ruled out" / "not excluded" are hedges, not
# negations (v1 parsed them as ABSENT through the `rule out` / `not` cues).
_RULED_OUT = r"(?:cannot|can'?t|could\s+not|couldn'?t|not|never)\s+(?:be\s+)?(?:entirely\s+|completely\s+|fully\s+)?(?:rule[d]?\s+out|exclud\w*)"
UNCERTAINTY_CUES = [
    _RULED_OUT, r"cannot be assessed", r"questionable",
    r"possible\b", r"\bprobable\b", r"\blikely\b", r"\bmay\b", r"\bsuggests?\b",
    r"\bpending\b", r"\bsuspected?\b", r"unclear",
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
    """Sentences of a report.

    A HARD LINE WRAP is whitespace, never a sentence boundary. The source
    reports are wrapped at arbitrary columns ("... expanded without\\n focal
    consolidation, pleural effusion or pneumothorax."); v1 split at every
    newline, which detached negation and uncertainty cues from the entities they
    modify and produced 3,344 false PRESENT mentions in 4,000 MIMIC reports
    (38% of all PRESENT mentions). Blank lines and sentence punctuation still
    bound sentences.
    """
    out = []
    for para in PARAGRAPH_SPLIT.split((text or "").replace("\r", "")):
        para = HARD_WRAP.sub(" ", para).strip()
        if para:
            out.extend(s.strip() for s in SENT_SPLIT.split(para) if s.strip())
    return out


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
        if cond == EXCLUSIVE_POSITIVE:
            # The phrase itself ("no acute abnormality") ASSERTS the absence of
            # acute findings, i.e. no_finding is present. v1 returned
            # polarity=absent here (it reused the sentence negation), which
            # inverted the meaning.
            polarity, mention_status = "present", "mentioned"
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
