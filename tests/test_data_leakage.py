"""Leakage guards (spec §5.2 / §19)."""
import pytest

from conftest import make_entry
from factroute.data.sampler import seeded_study_split, group_study_indices
from factroute.data.manifests import audit_splits
from factroute.data.pair_builder import build_instances
from factroute.utils.jsonl import validate_prediction, write_predictions, read_predictions


def test_study_split_keeps_studies_intact():
    inst = ([{"study_id": f"s{i}", "task": "t"} for i in range(100)])
    a, b = seeded_study_split(inst, [0.5, 0.5], seed=3)
    assert not (set(a) & set(b))
    assert len(a) + len(b) == 100
    g = group_study_indices(inst)
    assert all(len(v) == 1 for v in g.values())


def test_audit_catches_overlap():
    bad = [make_entry(split="train", patient="p1"),
           make_entry(split="test", patient="p1", study="s2")]
    assert not audit_splits(bad)["patient_disjoint"]


def test_report_instances_never_carry_reference_as_input():
    inst = build_instances([make_entry()], "report_sft")
    assert inst[0]["reference"] not in inst[0]["instruction"]
    assert "reference" not in inst[0]["image_paths"]


def test_fact_instances_label_not_in_question():
    inst = build_instances([make_entry()], "fact_prediction")
    for i in inst:
        assert i["question"].lower().count("yes") >= 1
        assert i["label_state"] not in i["question"]


def test_prediction_schema(tmp_path):
    good = {"study_id": "s1", "prediction": "text", "reference": "ref"}
    validate_prediction(good)
    with pytest.raises(ValueError):
        validate_prediction({"study_id": "s1"})                 # missing fields
    with pytest.raises(ValueError):
        validate_prediction({**good, "study_id": 7})            # wrong type
    p = tmp_path / "p.jsonl"
    write_predictions(str(p), [good])
    assert read_predictions(str(p)) == [good]


def test_verification_instances_restricted_to_split():
    entries = [make_entry(split="train"), make_entry(split="test", patient="p9",
                                                     study="s9")]
    inst = build_instances(entries, "fact_prediction", split="test")
    assert {i["split"] for i in inst} == {"test"}
