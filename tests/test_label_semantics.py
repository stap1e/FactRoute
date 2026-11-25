"""Label semantics and the Unmentioned / Absent / Uncertain / Unknown
distinction (review CR-03, MJ-13, MJ-16; spec §6).

Source facts this pins down: MIMIC-CXR labels are {1.0, 0.0, -1.0}, IU X-Ray
{1.0, 0.0}; no NaN cell exists in either file.
"""
import json
import math

import pytest

from conftest import make_entry, make_fact
from factroute import constants as C
from factroute.data.manifests import load_chen_annotation, dataset_statistics
from factroute.data.schemas import ManifestEntry
from factroute.data.pair_builder import build_instances
from factroute.data.fact_extractor import ConditionFactExtractor, stored_label_fact
from factroute.analysis.oracle_intervention import oracle_facts, assert_diagnostic_only


def test_label_state_domain():
    assert C.label_state(1.0) == "positive"
    assert C.label_state(0.0) == "negative"
    assert C.label_state(-1.0) == "uncertain"            # v1: folded into negative
    assert C.label_state(None) is None                   # unknown, never a verdict
    assert C.label_state(math.nan) is None
    with pytest.raises(ValueError):
        C.label_state(2.0)                               # unknown convention: fail loudly


def test_loader_keeps_uncertain_and_rejects_other_values(tmp_path):
    raw = {"train": [{"id": "x1", "subject_id": 9, "report": "Possible pneumonia.",
                      "image_path": ["p9/x1.jpg"], "ViewPosition": "PA",
                      "No Finding": 0.0, "Pneumonia": -1.0, "Edema": 1.0}],
           "val": [], "test": []}
    src = tmp_path / "annotation.json"
    src.write_text(json.dumps(raw))
    e = load_chen_annotation(str(src), "", "mimic_cxr")[0]
    assert e.labels["pneumonia"] == -1.0 and e.labels["edema"] == 1.0 and e.labels["fracture"] is None
    bad = {"train": [dict(raw["train"][0], Pneumonia=0.5)], "val": [], "test": []}
    src2 = tmp_path / "bad.json"
    src2.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="not a stored CheXpert value"):
        load_chen_annotation(str(src2), "", "mimic_cxr")


def test_manifest_entry_rejects_unknown_label_value():
    with pytest.raises(ValueError, match="label"):
        make_entry(labels={"edema": 3.0})
    make_entry(labels={"edema": -1.0})                   # uncertain is a valid stored value


def test_fact_prediction_targets_follow_label_states():
    e = make_entry(labels={"pneumonia": -1.0, "edema": 1.0, "atelectasis": 0.0})
    inst = {i["condition"]: i for i in build_instances([e], "fact_prediction")}
    assert inst["pneumonia"]["target"] == "UNCERTAIN"    # v1: "NO"
    assert inst["edema"]["target"] == "YES"
    assert inst["atelectasis"]["target"] == "NO"
    assert "fracture" not in inst                         # no label -> no verdict to teach


def test_stored_label_fact_polarity():
    e = make_entry(labels={"pneumonia": -1.0, "edema": 0.0})
    assert stored_label_fact(e, "pneumonia") == ("uncertain", "mentioned")
    assert stored_label_fact(e, "edema") == ("absent", "mentioned")
    assert stored_label_fact(e, "fracture") == ("uncertain", "unmentioned")


def test_condition_fact_extractor_records_label_semantics(tmp_path):
    src = tmp_path / "annotation.json"
    src.write_text("{}")
    ex = ConditionFactExtractor(str(src))
    e = make_entry(labels={"pneumonia": -1.0})
    facts = {f.entity: f for f in ex.extract(e)}
    assert (facts["pneumonia"].polarity, facts["pneumonia"].mention_status) == ("uncertain", "mentioned")
    assert ex.provenance["label_semantics"]["-1.0"] == "uncertain"
    assert set(facts) == set(C.CONDITIONS)


def test_statistics_name_label_states():
    st = dataset_statistics([make_entry(labels={"pneumonia": -1.0, "edema": 1.0})])["train"]
    assert st["label_distribution"]["pneumonia:uncertain"] == 1
    assert st["label_distribution"]["edema:positive"] == 1


def test_oracle_facts_keep_uncertain_and_guard_test():
    e = make_entry(labels={"pneumonia": -1.0, "edema": 0.0, "no_finding": 1.0})
    assert dict(oracle_facts(e)) == {"pneumonia": "uncertain", "edema": "absent"}
    with pytest.raises(ValueError, match="diagnostic-only"):
        assert_diagnostic_only("test")
    assert assert_diagnostic_only("test", allow_test_diagnostic=True)["test_used"] is True
    assert assert_diagnostic_only("val")["diagnostic_only"] is True
