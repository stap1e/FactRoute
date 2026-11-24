"""Fact extraction (spec §6.1): stored-label facts + sentence facts, cached,
with full provenance. Two extractors:

  ConditionFactExtractor  the 14 categorical facts from the stored CheXpert
                          labels (stable mechanism experiments, §6.1).
  ReportMentionExtractor  sentence-level candidate facts from report text
                          (rule-based parser; extraction_confidence kept low).

Nothing here is claimed to be noise-free ground truth (spec §6.1 prohibition);
provenance records extractor/version/checkpoint/config-hash/timestamp and the
cache lives in outputs (gitignored).
"""
import hashlib
import json
import os
import time

from .. import constants as C
from .schemas import FactRecord
from .report_parser import parse_report
from . import evidence_annotation as EA


def _config_hash(obj):
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:12]


class ConditionFactExtractor:
    """Categorical facts from stored labels. Labels: 1.0/0.0/None(blank).

    Semantics: 1.0 -> polarity=present; 0.0 -> polarity=absent; both
    mention_status=mentioned (the labeler decided from text). None ->
    mention_status=unmentioned, polarity=uncertain. required_evidence is the
    per-condition default (current_image) — these are image-side judgements.
    """
    extractor_name = "chexpert_labels_stored"
    version = "chen_annotation_v1"

    def __init__(self, source_path):
        self.source_path = source_path
        with open(source_path, "rb") as f:
            digest = hashlib.sha1(f.read(1 << 20)).hexdigest()[:12]  # head-hash
        self.provenance = {
            "extractor_name": self.extractor_name,
            "extractor_version": self.version,
            "checkpoint": None,
            "configuration_hash": digest,
            "source_file": os.path.basename(source_path),
        }

    def extract(self, entry):
        facts = []
        ts = {"extraction_timestamp": time.strftime("%F %T")}
        for cond in C.CONDITIONS:
            v = entry.labels.get(cond)
            if v is None:
                polarity, mention = C.POLARITY_UNCERTAIN, C.MENTION_UNMENTIONED
            elif v == C.LABEL_POSITIVE:
                polarity, mention = C.POLARITY_PRESENT, C.MENTION_MENTIONED
            else:
                polarity, mention = C.POLARITY_ABSENT, C.MENTION_MENTIONED
            f = FactRecord(
                fact_id=f"{entry.study_id}:{cond}:label",
                study_id=entry.study_id, entity=cond,
                polarity=polarity, mention_status=mention,
                required_evidence=EA.CONDITION_EVIDENCE[cond],
                annotation_provenance={**self.provenance, **ts},
            )
            facts.append(EA.annotate_fact(f))
        return facts


class ReportMentionExtractor:
    """Sentence-level candidate facts from the report text (rule-based)."""
    extractor_name = "rule_report_parser"
    version = "v1"

    def __init__(self):
        self.provenance = {
            "extractor_name": self.extractor_name,
            "extractor_version": self.version,
            "checkpoint": None,
            "configuration_hash": _config_hash(C.CONDITION_PATTERNS
                                               if hasattr(C, "CONDITION_PATTERNS")
                                               else __import__(
                                                   "factroute.data.report_parser",
                                                   fromlist=["CONDITION_PATTERNS"]
                                               ).CONDITION_PATTERNS),
        }

    def extract(self, entry):
        mentions, _flags = parse_report(entry.report["findings"])
        facts, ts = [], {"extraction_timestamp": time.strftime("%F %T")}
        for i, m in enumerate(mentions):
            f = FactRecord(
                fact_id=f"{entry.study_id}:{m['cond']}:s{i}",
                study_id=entry.study_id, entity=m["cond"],
                laterality=m["laterality"],
                polarity=m["polarity"], severity=None,
                mention_status=m["mention_status"],
                source_sentence=m["sentence"], source_span=m["span"],
                extraction_confidence=0.6,          # honest: rules are coarse
                annotation_provenance={**self.provenance, **ts},
            )
            EA.set_required_evidence(f, m["sentence"])
            facts.append(EA.annotate_fact(f))
        return facts


def extract_and_cache(entries, extractor, cache_path, limit=None):
    """Extract facts for entries with a JSONL cache keyed by study_id."""
    done = {}
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    done[d["study_id"]] = d
    items = entries if limit is None else entries[:limit]
    out_path = cache_path + ".new" if done else cache_path
    n_new = 0
    with open(out_path, "w") as f:
        for e in items:
            if e.study_id in done:
                f.write(json.dumps(done[e.study_id], ensure_ascii=False) + "\n")
                continue
            facts = extractor.extract(e)
            rec = {"study_id": e.study_id,
                   "facts": [x.to_dict() for x in facts]}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_new += 1
    if done and n_new:                      # merge old cache back
        os.replace(out_path, cache_path)
    elif done:
        os.remove(out_path)
    with open(cache_path) as f:
        records = [json.loads(line) for line in f if line.strip()]
    return records
