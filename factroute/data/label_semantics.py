"""Fact-label semantics and supervision eligibility (task A).

One resolver turns the label SOURCES of a study into a FactLabel for one
observation. It keeps apart what v1 conflated (a stored 0.0 read as a clinical
negative, review CR-03):

  clinical polarity     positive | negative | uncertain | unknown — what the label
                        source states about the finding
  mention status        mentioned | negated | unlabelled | unknown — how the
                        finding was labelled in the reference report
  label availability    whether any source states a clinical polarity
  evidence              REQUIRED type + availability on the model's INPUT side;
                        independent of the polarity (a hedged statement about the
                        current image and a definite statement about a prior image
                        are different facts)
  supervision           which targets the cell may back, and why not the others

Sources (ManifestEntry)
  labels           1.0 positive | -1.0 uncertain | 0.0 NEGATED OR UNLABELLED
                   (merged at the source) | None no label
  explicit_labels  an explicit-negative-capable source (MIMIC-CXR: the official
                   CheXpert table, see data.label_sources): 1.0 positive | 0.0
                   NEGATED mention (the labeler classified it as negated) | -1.0
                   uncertain | None NO POLARITY. A missing key / empty dict = no
                   such source for that cell.

What a blank official cell means (measured, docs/fact_label_semantics_audit.md):
NOT "unmentioned". The labeler assigns no polarity to many findings that the
report plainly negates ("No pneumothorax." is blank in most reports that
contain it), so a blank cell is unmentioned OR an unrecognised negation/hedge.
It is therefore masked, never a negative; only a labeler 0.0 backs a NO target.

Rules
  * a NO target needs an explicit negative — a stored 0.0 alone never becomes one;
  * unlabelled, merged-zero, unlabelled-source and conflicting cells are MASKED
    from supervised classification (polarity unknown), never relabelled;
  * `no_finding` is read from its own label only: it is never derived as the
    complement of the other observations.
"""
from collections import Counter
from dataclasses import dataclass
from typing import Optional

from .. import constants as C
from . import evidence_annotation as EA

# Clinical polarity.
POSITIVE, NEGATIVE, UNCERTAIN, UNKNOWN = "positive", "negative", "uncertain", "unknown"
# Mention status.
MENTIONED, NEGATED, UNLABELLED, UNKNOWN_MENTION = "mentioned", "negated", "unlabelled", "unknown"
POLARITIES = (POSITIVE, NEGATIVE, UNCERTAIN, UNKNOWN)

# Supervised targets.
TARGET_YES, TARGET_NO, TARGET_UNCERTAIN = "YES", "NO", "UNCERTAIN"
BINARY_POSITIVE, BINARY_NEGATIVE = "positive", "negative"

# Label sources and the rule that fixed a cell's polarity.
SOURCE_EXPLICIT = "explicit_negative_source+stored"
SOURCE_STORED_ONLY = "stored_only"
SOURCE_NONE = "none"
REASON_EXPLICIT_POSITIVE = "explicit_positive"
REASON_EXPLICIT_NEGATIVE = "explicit_negative"
REASON_UNCERTAIN = "uncertain_mention"
REASON_NO_EXPLICIT_POLARITY = "masked_no_explicit_polarity"
REASON_MERGED_ZERO = "masked_merged_zero"
REASON_NO_LABEL = "masked_no_label"
REASON_CONFLICT = "masked_source_conflict"
REASONS = (REASON_EXPLICIT_POSITIVE, REASON_EXPLICIT_NEGATIVE, REASON_UNCERTAIN,
           REASON_NO_EXPLICIT_POLARITY, REASON_MERGED_ZERO, REASON_NO_LABEL, REASON_CONFLICT)

# `no_finding` is an ordinary label cell for the resolver, but NOT an independent
# pathology: its value is never derived from the other observations.
NON_COMPLEMENT_CONDITIONS = ("no_finding",)

_RECORD_POLARITY = {POSITIVE: C.POLARITY_PRESENT, NEGATIVE: C.POLARITY_ABSENT,
                    UNCERTAIN: C.POLARITY_UNCERTAIN, UNKNOWN: C.POLARITY_UNKNOWN}
# An unlabelled cell maps to FactRecord (unknown, unknown): "unmentioned" would
# claim more than the source states.
_RECORD_MENTION = {MENTIONED: C.MENTION_MENTIONED, NEGATED: C.MENTION_ABSENT,
                   UNLABELLED: C.MENTION_UNKNOWN, UNKNOWN_MENTION: C.MENTION_UNKNOWN}


@dataclass(frozen=True)
class FactLabel:
    entity: str
    polarity: str                       # POSITIVE | NEGATIVE | UNCERTAIN | UNKNOWN
    mention_status: str                 # MENTIONED | NEGATED | UNLABELLED | UNKNOWN_MENTION
    label_available: bool               # a source states a clinical polarity
    label_source: str
    stored_value: Optional[float]
    explicit_value: Optional[float]     # the explicit source's value (None: no polarity)
    has_explicit: bool                  # an explicit source covered this cell
    reason: str                         # the rule that fixed the polarity
    required_evidence: str
    evidence_availability: str

    @property
    def record_states(self):
        """(polarity, mention_status) in the FactRecord vocabulary."""
        return _RECORD_POLARITY[self.polarity], _RECORD_MENTION[self.mention_status]


def resolve_label(entry, cond):
    """ManifestEntry + observation -> FactLabel (see the module rules)."""
    stored = entry.labels.get(cond)
    has_explicit = cond in (entry.explicit_labels or {})
    explicit = entry.explicit_labels.get(cond) if has_explicit else None
    req = EA.CONDITION_EVIDENCE.get(cond, C.REQUIRED_EVIDENCE_UNKNOWN)
    avail = (C.EVIDENCE_AVAILABLE if req == C.REQUIRED_EVIDENCE_CURRENT_IMAGE
             else C.EVIDENCE_UNKNOWN)
    source = SOURCE_EXPLICIT if has_explicit else (
        SOURCE_STORED_ONLY if stored is not None else SOURCE_NONE)
    state = C.label_state(stored)

    conflict = (UNKNOWN, UNKNOWN_MENTION, REASON_CONFLICT)
    if state == "positive":
        pol, men, reason = ((POSITIVE, MENTIONED, REASON_EXPLICIT_POSITIVE)
                            if not has_explicit or explicit == 1.0 else conflict)
    elif state == "uncertain":
        pol, men, reason = ((UNCERTAIN, MENTIONED, REASON_UNCERTAIN)
                            if not has_explicit or explicit == -1.0 else conflict)
    elif state == "merged_zero":
        if not has_explicit:
            pol, men, reason = UNKNOWN, UNKNOWN_MENTION, REASON_MERGED_ZERO
        elif explicit == 0.0:
            pol, men, reason = NEGATIVE, NEGATED, REASON_EXPLICIT_NEGATIVE
        elif explicit is None:
            pol, men, reason = UNKNOWN, UNLABELLED, REASON_NO_EXPLICIT_POLARITY
        else:
            pol, men, reason = conflict
    else:                               # no stored label
        pol, men, reason = ((UNKNOWN, UNKNOWN_MENTION, REASON_NO_LABEL)
                            if not has_explicit or explicit is None else conflict)
    return FactLabel(entity=cond, polarity=pol, mention_status=men,
                     label_available=pol != UNKNOWN, label_source=source,
                     stored_value=stored, explicit_value=explicit, has_explicit=has_explicit,
                     reason=reason, required_evidence=req, evidence_availability=avail)


def supervision_eligibility(label, include_uncertain=True):
    """Which supervised targets one label cell may back.

    fact_qa : 'YES' | 'NO' | 'UNCERTAIN' | None — generative fact-QA target (B2 / B7)
    binary  : 'positive' | 'negative' | None — probes, matched pairs, ranking
    A None target is a MASK: the cell is dropped from that objective, never
    relabelled. `reason` names the rule that decided. Clinical uncertainty is a
    legitimate QA target only; it never enters a binary objective.
    """
    if label.polarity == POSITIVE:
        qa, binary, reason = TARGET_YES, BINARY_POSITIVE, REASON_EXPLICIT_POSITIVE
    elif label.polarity == NEGATIVE:
        qa, binary, reason = TARGET_NO, BINARY_NEGATIVE, REASON_EXPLICIT_NEGATIVE
    elif label.polarity == UNCERTAIN:
        qa = TARGET_UNCERTAIN if include_uncertain else None
        binary, reason = None, REASON_UNCERTAIN
    else:
        qa = binary = None
        reason = label.reason
    return {"fact_qa": qa, "binary": binary, "reason": reason}


def labelled_cells(entry):
    """FactLabel for every observation of one study (canonical order)."""
    return [resolve_label(entry, cond) for cond in C.CONDITIONS]


def rule_mention_eligibility(facts):
    """{fact_id: eligibility} for the rule-parsed mention facts of ONE study.

    The rule parser is an UNAUDITED instrument (against the label sources on
    4,000 MIMIC train reports: PRESENT mentions P=0.56 / R=0.49; its negated
    mentions agree with a labeler negation in only 12% of cases), so none of its
    facts backs a supervised target until a human audit validates it. An entity
    stated with two definite polarities in the same report is additionally
    flagged contradictory.
    """
    definite = {}
    for f in facts:
        if f.polarity in (C.POLARITY_PRESENT, C.POLARITY_ABSENT):
            definite.setdefault(f.entity, set()).add(f.polarity)
    contradictory = {e for e, pols in definite.items() if len(pols) > 1}
    out = {}
    for f in facts:
        reason = ("contradictory_mentions" if f.entity in contradictory
                  else "rule_parser_unaudited")
        out[f.fact_id] = {"fact_qa": None, "binary": None, "reason": reason}
    return out


def audit_entries(entries):
    """Label-provenance and supervision-eligibility counts over manifest entries.

    Per split: why each cell has the polarity it has, the resulting polarity and
    target counts, the same per observation, and how `no_finding` behaves (it is
    reported, never derived: `positive_with_other_positive` shows how often the
    labeler set it next to another positive observation).
    """
    out = {}
    for split in ("train", "val", "test"):
        items = [e for e in entries if e.split == split]
        reasons, pols, qa, binary = Counter(), Counter(), Counter(), Counter()
        per_cond = {}
        nof = Counter()
        for e in items:
            cells = labelled_cells(e)
            other_positive = any(l.polarity == POSITIVE and l.entity != "no_finding"
                                 for l in cells)
            for l in cells:
                reasons[l.reason] += 1
                pols[l.polarity] += 1
                el = supervision_eligibility(l)
                if el["fact_qa"]:
                    qa[el["fact_qa"]] += 1
                if el["binary"]:
                    binary[el["binary"]] += 1
                per_cond.setdefault(l.entity, Counter())[l.reason] += 1
                if l.entity == "no_finding":
                    nof[l.reason] += 1
                    if l.polarity == POSITIVE:
                        nof["positive_total"] += 1
                        nof["positive_with_other_positive"] += int(other_positive)
        out[split] = {
            "n_studies": len(items),
            "n_studies_with_explicit_source": sum(1 for e in items if e.explicit_labels),
            "cells_by_reason": dict(reasons),
            "cells_by_polarity": dict(pols),
            "fact_qa_targets": dict(qa),
            "binary_targets": dict(binary),
            "per_condition_reasons": {c: dict(n) for c, n in per_cond.items()},
            "no_finding": dict(nof),
        }
    return out


__all__ = ["FactLabel", "POSITIVE", "NEGATIVE", "UNCERTAIN", "UNKNOWN", "MENTIONED",
           "NEGATED", "UNLABELLED", "UNKNOWN_MENTION", "TARGET_YES", "TARGET_NO",
           "TARGET_UNCERTAIN", "BINARY_POSITIVE", "BINARY_NEGATIVE", "SOURCE_EXPLICIT",
           "SOURCE_STORED_ONLY", "SOURCE_NONE", "REASON_EXPLICIT_POSITIVE",
           "REASON_EXPLICIT_NEGATIVE", "REASON_UNCERTAIN", "REASON_NO_EXPLICIT_POLARITY",
           "REASON_MERGED_ZERO", "REASON_NO_LABEL", "REASON_CONFLICT",
           "NON_COMPLEMENT_CONDITIONS", "resolve_label", "supervision_eligibility",
           "labelled_cells", "rule_mention_eligibility", "audit_entries"]
