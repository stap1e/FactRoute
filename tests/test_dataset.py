"""Dataset/manifest invariants (spec §5.2)."""
import json
import math

import pytest

from conftest import make_entry
from factroute.data.schemas import ManifestEntry
from factroute.data.manifests import (audit_splits, dataset_statistics,
                                      load_chen_annotation, write_manifests,
                                      load_manifest)


def test_entry_validation():
    with pytest.raises(ValueError):
        make_entry(image_paths=[])          # missing image
    with pytest.raises(ValueError):
        make_entry(split="deploy")
    with pytest.raises(ValueError):
        make_entry(labels={"cancer": 1.0})  # unknown condition


def test_patient_overlap_detected():
    entries = [make_entry(split="train", patient="p1"),
               make_entry(split="test", patient="p1")]
    audit = audit_splits(entries)
    assert not audit["patient_disjoint"]
    assert audit["problems"]


def test_disjoint_passes():
    entries = [make_entry(split="train", patient="p1"),
               make_entry(split="test", patient="p2")]
    assert audit_splits(entries)["patient_disjoint"]


def test_statistics_flags():
    stats = dataset_statistics([make_entry(),
                                make_entry(split="val", patient="p2",
                                           study="s2")])
    assert stats["train"]["n_studies"] == 1
    assert stats["train"]["positive_counts"] == {"no_finding": 1}


def test_chen_loader(tmp_path):
    raw = {"train": [{
        "id": "x1", "study_id": 1, "subject_id": 9,
        "report": "Clear chest.",
        "image_path": ["p9/x1.jpg"], "split": "train", "ViewPosition": "PA",
        "No Finding": 1.0, "Cardiomegaly": 0.0, "Edema": None}],
        "val": [], "test": []}
    src = tmp_path / "annotation.json"
    src.write_text(json.dumps(raw))
    entries = load_chen_annotation(str(src), "", "mimic_cxr")
    e = entries[0]
    assert e.labels["no_finding"] == 1.0
    assert e.labels["edema"] is None            # NaN/blank -> None
    out = tmp_path / "proc"
    paths, audit, _ = write_manifests(entries, str(out))
    assert audit["patient_disjoint"]
    back = load_manifest(str(out), "train")
    assert back[0].to_dict() == e.to_dict()


def test_manifest_entry_requires_images():
    d = make_entry().to_dict()
    d["image_paths"] = []
    with pytest.raises(ValueError):
        ManifestEntry.from_dict(d)


def _nan(v):
    return v is not None and isinstance(v, float) and math.isnan(v)
