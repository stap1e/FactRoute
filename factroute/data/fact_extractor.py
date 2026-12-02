"""Fact extraction (spec §6.1): stored-label facts + sentence facts, cached,
with full provenance. Two extractors:

  ConditionFactExtractor  the 14 categorical facts from the stored CheXpert
                          labels (stable mechanism experiments, §6.1).
  ReportMentionExtractor  sentence-level candidate facts from report text
                          (rule-based parser; extraction_confidence kept low).

Nothing here is claimed to be noise-free ground truth (spec §6.1 prohibition);
provenance records extractor/version/checkpoint/config-hash/timestamp and the
cache lives in outputs (gitignored).

Cache contract (review MJ-04): the cache is keyed by study_id AND validated
against the extractor's provenance (sidecar `<cache>.provenance.json`). A cache
written by another extractor version or rule set is stale and is rebuilt, never
reused. Records for studies outside the current call are kept (v1 replaced the
file with the current subset, silently dropping earlier records).
"""
import hashlib
import json
import os
import time

from .. import constants as C
from . import label_semantics as LS
from .schemas import FactRecord, fact_source_distribution
from .report_parser import parse_report
from . import evidence_annotation as EA
from . import report_parser as RP

CACHE_FORMAT = 2


def _config_hash(obj):
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:12]


def stored_label_fact(entry, cond):
    """(polarity, mention_status) for one label cell, in the FactRecord vocabulary.

    Resolved by data.label_semantics: a stored 0.0 is a clinical negative only
    when an explicit-negative source says so (official CheXpert 0.0 = a negated
    mention). A cell the explicit source left blank is (unknown, unknown) — the
    labeler misses negations, so blank is NOT "unmentioned"; a merged zero
    without such a source is (unknown, unknown) too. v1 returned (absent,
    mentioned) for every stored 0.0. The reason is in FactRecord.supervision.
    """
    return LS.resolve_label(entry, cond).record_states


class ConditionFactExtractor:
    """Categorical facts from the label sources (see stored_label_fact).

    required_evidence is the per-condition default (current_image): these are
    image-side judgements as recorded by the labeler from the report text. Each
    fact carries its label provenance (`label_source`, stored/explicit value) and
    its supervision eligibility.
    """
    extractor_name = "chexpert_labels_stored"
    version = "chen_annotation_v3_explicit"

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
            "label_semantics": {"1.0": "present", "0.0": "negative-or-unlabelled (resolved "
                                "by the explicit source when available)",
                                "-1.0": "uncertain", "null": "no label"},
        }

    def extract(self, entry):
        facts = []
        ts = {"extraction_timestamp": time.strftime("%F %T")}
        for cond in C.CONDITIONS:
            lab = LS.resolve_label(entry, cond)
            polarity, mention = lab.record_states
            f = FactRecord(
                fact_id=f"{entry.study_id}:{cond}:label",
                study_id=entry.study_id, entity=cond,
                polarity=polarity, mention_status=mention,
                required_evidence=EA.CONDITION_EVIDENCE[cond],
                label_source=lab.label_source, label_available=lab.label_available,
                supervision=LS.supervision_eligibility(lab),
                annotation_provenance={**self.provenance, **ts,
                                       "stored_value": lab.stored_value,
                                       "explicit_value": (lab.explicit_value if lab.has_explicit
                                                          else "unavailable")},
            )
            facts.append(EA.annotate_fact(f))
        return facts


class ReportMentionExtractor:
    """Sentence-level candidate facts from the report text (rule-based)."""
    extractor_name = "rule_report_parser"

    def __init__(self):
        self.version = RP.PARSER_VERSION
        self.provenance = {
            "extractor_name": self.extractor_name,
            "extractor_version": self.version,
            "checkpoint": None,
            "configuration_hash": _config_hash({
                "negation": RP.NEGATION_CUES, "uncertainty": RP.UNCERTAINTY_CUES,
                "conditions": RP.CONDITION_PATTERNS,
                "laterality": RP.LATERALITY_PATTERNS,
                "temporal": EA.TEMPORAL_PATTERNS, "context": EA.CONTEXT_PATTERNS,
            }),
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
                label_source="rule_report_parser",
                label_available=m["polarity"] in (C.POLARITY_PRESENT, C.POLARITY_ABSENT),
                annotation_provenance={**self.provenance, **ts},
            )
            EA.set_required_evidence(f, m["sentence"])
            facts.append(EA.annotate_fact(f))
        # Rule-parsed facts are candidates until the parser passes a human audit:
        # none of them backs a supervised target (data.label_semantics).
        elig = LS.rule_mention_eligibility(facts)
        for f in facts:
            f.supervision = elig[f.fact_id]
        return facts


def _sidecar(cache_path):
    return cache_path + ".provenance.json"


def _provenance_of(extractor):
    return {k: v for k, v in extractor.provenance.items() if k != "extraction_timestamp"}


def _read_records(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def read_fact_cache(cache_path):
    """Records of a cache file (raises if the sidecar provenance is missing)."""
    if not os.path.exists(_sidecar(cache_path)):
        raise FileNotFoundError(f"{cache_path} has no provenance sidecar; rebuild it "
                                "with scripts/extract_facts.py")
    return _read_records(cache_path)


def extract_and_cache(entries, extractor, cache_path, log=print, cache_key=None):
    """Extract facts for `entries` with a provenance-validated JSONL cache.

    `cache_key` (dict, e.g. the manifest sha1) is folded into the validation
    provenance, so a rebuilt source invalidates the cache too. Returns the
    records of the WHOLE cache file after the call (earlier studies included)
    and the number of freshly extracted studies. `log` receives one line when a
    stale cache is discarded.
    """
    prov = {**_provenance_of(extractor), **(cache_key or {})}
    done = {}
    if os.path.exists(cache_path):
        stale = True
        if os.path.exists(_sidecar(cache_path)):
            with open(_sidecar(cache_path)) as f:
                meta = json.load(f)
            stale = meta.get("cache_format") != CACHE_FORMAT or meta.get("provenance") != prov
        if stale:
            log(f"[facts] cache {os.path.basename(cache_path)} is stale (other extractor "
                "version or rules): rebuilding, earlier records dropped")
        else:
            for rec in _read_records(cache_path):
                done[rec["study_id"]] = rec
    n_new = 0
    for e in entries:
        if e.study_id in done:
            continue
        done[e.study_id] = {"study_id": e.study_id,
                            "facts": [x.to_dict() for x in extractor.extract(e)]}
        n_new += 1
    os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
    tmp = cache_path + ".tmp"
    with open(tmp, "w") as f:
        for rec in done.values():
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    os.replace(tmp, cache_path)
    with open(_sidecar(cache_path), "w") as f:
        json.dump({"cache_format": CACHE_FORMAT, "provenance": prov,
                   "n_records": len(done)}, f, indent=1)
    return list(done.values()), n_new


__all__ = ["ConditionFactExtractor", "ReportMentionExtractor", "extract_and_cache",
           "read_fact_cache", "stored_label_fact", "fact_source_distribution"]
