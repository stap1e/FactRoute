"""Explicit-negative label sources (task A: repair fact-label semantics).

The Chen-format annotation stores the CheXpert labeler's result with BLANK
cells folded into 0.0, so a stored 0.0 is "negated OR unlabelled" and cannot
back a NO target. The official MIMIC-CXR tables keep the states apart and are
only READ here (the source files are never modified):

  mimic-cxr-2.0.0-chexpert.csv   1.0 positive | 0.0 NEGATED mention (the labeler
                                classified it as negated) | '' NO POLARITY
  mimic-cxr-2.0.0-split.csv      official train / validate / test, one split per study
  mimic-cxr-2.0.0-metadata.csv   ViewPosition, pixel size, study date/time per dicom

A blank official cell is NOT "unmentioned": the labeler assigns no polarity to
many findings the report plainly negates ("No pneumothorax." is blank in most
reports containing it). Blank cells are masked, never negative.

`load_official_chexpert` is keyed (subject_id, study_id) as strings; the MIMIC
loader hands the mapping to manifests.load_chen_annotation, which stores each
study's row as ManifestEntry.explicit_labels. `label_agreement` and
`split_provenance` audit how the manifest relates to those tables.
"""
import csv
import hashlib
from collections import Counter

from .manifests import LABEL_KEY_MAP

CHEXPERT_FILE = "mimic-cxr-2.0.0-chexpert.csv"
SPLIT_FILE = "mimic-cxr-2.0.0-split.csv"
METADATA_FILE = "mimic-cxr-2.0.0-metadata.csv"
# official split name -> this repository's split name
OFFICIAL_SPLIT_NAMES = {"train": "train", "validate": "val", "test": "test"}


def file_sha1(path):
    """Full-file SHA-1 (provenance of a label source)."""
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _value(cell):
    return None if cell == "" else float(cell)


def load_official_chexpert(path):
    """{(subject_id, study_id): {cond: 1.0 | 0.0 | -1.0 | None}}; None = no polarity."""
    out = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            out[(row["subject_id"], row["study_id"])] = {
                LABEL_KEY_MAP[k]: _value(row[k]) for k in LABEL_KEY_MAP}
    return out


def load_official_split(path):
    """{study_id: official split name}; a study listed under two splits raises."""
    out = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            prev = out.setdefault(row["study_id"], row["split"])
            if prev != row["split"]:
                raise ValueError(f"the official split lists study {row['study_id']} as both "
                                 f"{prev!r} and {row['split']!r}")
    return out


def load_official_metadata(path):
    """{dicom_id: {subject_id, study_id, view_position, rows, columns, study_date,
    study_time}} — acquisition metadata used to document matched-pair quality."""
    out = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            out[row["dicom_id"]] = {
                "subject_id": row["subject_id"], "study_id": row["study_id"],
                "view_position": row.get("ViewPosition") or None,
                "rows": int(row["Rows"]) if row.get("Rows") else None,
                "columns": int(row["Columns"]) if row.get("Columns") else None,
                "study_date": row.get("StudyDate") or None,
                "study_time": row.get("StudyTime") or None,
            }
    return out


def expected_stored(explicit_value):
    """What the Chen annotation stores for an official value (blank becomes 0.0)."""
    return 0.0 if explicit_value is None else explicit_value


def label_agreement(entries):
    """Stored labels against the explicit source, over every cell the source covers.

    -> {"n_studies", "n_studies_with_explicit_source", "n_studies_without": n,
        "n_cells", "contradictions": n, "joint": {"<stored>|<explicit>": n}}
    A contradiction is a stored value other than expected_stored(explicit).
    """
    joint = Counter()
    n_with = n_cells = n_bad = 0
    for e in entries:
        if not e.explicit_labels:
            continue
        n_with += 1
        for cond, ex in e.explicit_labels.items():
            st = e.labels.get(cond)
            n_cells += 1
            joint[f"{st}|{ex}"] += 1
            if st != expected_stored(ex):
                n_bad += 1
    return {"n_studies": len(entries), "n_studies_with_explicit_source": n_with,
            "n_studies_without_explicit_source": len(entries) - n_with,
            "n_cells": n_cells, "contradictions": n_bad, "joint": dict(sorted(joint.items()))}


def split_provenance(entries, official_split):
    """Manifest split against the official record split, per study.

    -> {"n_studies", "n_with_official_split", "n_without": n, "all_match": bool,
        "cross_tab": {"<manifest split>-><official split>": n}}
    Studies without a source_study_id or an official row are counted, not guessed.
    """
    cross = Counter()
    n_missing = 0
    for e in entries:
        sid = e.metadata.get("source_study_id")
        off = official_split.get(str(sid)) if sid is not None else None
        if off is None:
            n_missing += 1
            continue
        cross[f"{e.split}->{OFFICIAL_SPLIT_NAMES.get(off, off)}"] += 1
    n_ok = sum(cross.values())
    return {"n_studies": len(entries), "n_with_official_split": n_ok, "n_without": n_missing,
            "all_match": bool(n_ok) and n_missing == 0
            and all(k.split("->")[0] == k.split("->")[1] for k in cross),
            "cross_tab": dict(sorted(cross.items()))}


__all__ = ["CHEXPERT_FILE", "SPLIT_FILE", "METADATA_FILE", "OFFICIAL_SPLIT_NAMES",
           "file_sha1", "load_official_chexpert", "load_official_split",
           "load_official_metadata", "expected_stored", "label_agreement",
           "split_provenance"]
