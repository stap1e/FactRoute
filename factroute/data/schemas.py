"""Core data schemas (spec §5.3 / §6). Validation + (de)serialisation only.

Two record types:
  ManifestEntry  one STUDY of a dataset manifest (images, report, context, labels)
  FactRecord     one medical fact of a study (entity/polarity/evidence states)

Invariants enforced here:
  * UNMENTIONED is not ABSENT (separate fields);
  * evidence_availability is three-valued and Unknown-preserving;
  * every FactRecord carries annotation_provenance;
  * a stored 0.0 is not a clinical negative: the clinical polarity of a label
    cell comes from data.label_semantics.resolve_label, which separates a negated
    mention from an unlabelled cell through `explicit_labels` (task A).
"""
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional

from .. import constants as C


def _req(key, default=None):
    return default


def _check_label_domain(study_id, source, cond, v):
    try:
        C.label_state(v)                  # domain: {1.0, 0.0, -1.0, None}
    except ValueError as err:
        raise ValueError(f"study {study_id}: {source} {cond}={v!r}: {err}") from None


@dataclass
class ManifestEntry:
    dataset: str
    patient_id: str
    study_id: str
    split: str
    image_paths: List[str]
    views: List[str]
    clinical_context: Dict[str, str] = field(default_factory=lambda: {
        "indication": "", "history": "", "technique": "", "comparison": ""})
    report: Dict[str, str] = field(default_factory=lambda: {"findings": "", "impression": ""})
    # cond -> 1.0 positive | 0.0 negative-or-unlabelled (merged at the source)
    #        | -1.0 uncertain | None no label
    labels: Dict[str, Optional[float]] = field(default_factory=dict)
    # cond -> 1.0 positive | 0.0 NEGATED MENTION | -1.0 uncertain | None NO POLARITY
    # (unmentioned, or a negation/hedge the labeler missed — never read as
    # "unmentioned"), from an explicit-negative-capable source (MIMIC-CXR official
    # CheXpert table). {} or a missing key = no such source for that cell.
    explicit_labels: Dict[str, Optional[float]] = field(default_factory=dict)
    metadata: Dict = field(default_factory=dict)

    def __post_init__(self):
        if not self.image_paths:
            raise ValueError(f"study {self.study_id}: empty image_paths")
        if self.split not in ("train", "val", "test"):
            raise ValueError(f"study {self.study_id}: bad split '{self.split}'")
        unknown = set(self.labels) - set(C.CONDITIONS)
        if unknown:
            raise ValueError(f"study {self.study_id}: unknown conditions {sorted(unknown)}")
        for cond, v in self.labels.items():
            _check_label_domain(self.study_id, "label", cond, v)
        unknown = set(self.explicit_labels) - set(C.CONDITIONS)
        if unknown:
            raise ValueError(f"study {self.study_id}: unknown explicit conditions {sorted(unknown)}")
        for cond, v in self.explicit_labels.items():
            _check_label_domain(self.study_id, "explicit label", cond, v)

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        return cls(**d)


@dataclass
class FactRecord:
    fact_id: str
    study_id: str
    entity: str                       # condition name or fine-grained entity
    anatomy: str = "chest"
    laterality: Optional[str] = None  # None / left / right / bilateral
    polarity: str = C.POLARITY_UNCERTAIN
    severity: Optional[str] = None
    temporal_status: str = "not_specified"
    mention_status: str = C.MENTION_UNMENTIONED
    source_sentence: str = ""
    source_span: Optional[List[int]] = None
    required_evidence: str = C.REQUIRED_EVIDENCE_UNKNOWN
    evidence_availability: str = C.EVIDENCE_UNKNOWN
    evidence_sufficiency: str = C.EVIDENCE_UNKNOWN   # never claimed known by rules
    extraction_confidence: Optional[float] = None
    annotation_provenance: Dict = field(default_factory=dict)
    # Label provenance and supervision eligibility (task A); None = not assessed.
    label_source: Optional[str] = None
    label_available: Optional[bool] = None
    supervision: Dict[str, Optional[str]] = field(default_factory=dict)

    def __post_init__(self):
        if self.polarity not in (C.POLARITY_PRESENT, C.POLARITY_ABSENT,
                                 C.POLARITY_UNCERTAIN, C.POLARITY_UNKNOWN):
            raise ValueError(f"fact {self.fact_id}: bad polarity '{self.polarity}'")
        if self.mention_status not in (C.MENTION_MENTIONED, C.MENTION_ABSENT,
                                       C.MENTION_UNMENTIONED, C.MENTION_UNKNOWN):
            raise ValueError(f"fact {self.fact_id}: bad mention_status")
        if self.evidence_availability not in (C.EVIDENCE_AVAILABLE,
                                              C.EVIDENCE_UNAVAILABLE, C.EVIDENCE_UNKNOWN):
            raise ValueError(f"fact {self.fact_id}: bad evidence_availability")
        if not self.annotation_provenance:
            raise ValueError(f"fact {self.fact_id}: missing annotation_provenance")

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        return cls(**d)


def fact_source_distribution(facts):
    """Counts by (required_evidence, evidence_availability) — M1 statistics."""
    dist = {}
    for f in facts:
        k = (f.required_evidence, f.evidence_availability)
        dist[k] = dist.get(k, 0) + 1
    return {f"{req}|{av}": n for (req, av), n in sorted(dist.items())}
