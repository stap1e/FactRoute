"""Label semantics: Unmentioned / Negated / Uncertain / Unknown (review CR-03,
MJ-13; task A).

Source facts (docs/fact_label_semantics_audit.md): the Chen annotation stores
0.0 for both NEGATED and UNMENTIONED findings; the official MIMIC-CXR CheXpert
table separates them (0.0 = negated mention, blank = NO labeler polarity: unmentioned
or a negation the labeler missed). A stored 0.0 is therefore never a clinical
negative on its own, and a NO target needs the explicit source.
"""
import json
import math

import pytest

from conftest import make_entry, make_fact
from factroute import constants as C
from factroute.data import label_semantics as LS
from factroute.data import label_sources as Src
from factroute.data.manifests import load_chen_annotation, dataset_statistics
from factroute.data.schemas import ManifestEntry, FactRecord
from factroute.data.pair_builder import build_instances
from factroute.data.fact_extractor import (ConditionFactExtractor, ReportMentionExtractor,
                                           stored_label_fact)
from factroute.data import evidence_annotation as EA
from factroute.analysis.oracle_intervention import oracle_facts, assert_diagnostic_only
from factroute.analysis.image_intervention import matched_counterfactual_pairs


def entry(stored=None, explicit=None, **kw):
    labels = {"no_finding": 1.0} if stored is None else stored
    return make_entry(labels=labels, explicit_labels=explicit or {}, **kw)


def resolve(e, cond):
    return LS.resolve_label(e, cond)


def targets(e):
    return {i["condition"]: i["target"] for i in build_instances([e], "fact_prediction")}


# -- stored-value domain ------------------------------------------------------
def test_label_state_domain():
    assert C.label_state(1.0) == "positive"
    assert C.label_state(0.0) == "merged_zero"                 # NOT a clinical negative
    assert C.label_state(-1.0) == "uncertain"                  # v1: folded into negative
    assert C.label_state(None) is None                         # unknown, never a verdict
    assert C.label_state(math.nan) is None
    with pytest.raises(ValueError):
        C.label_state(2.0)                                     # unknown convention: fail loudly


def test_loader_keeps_uncertain_and_rejects_other_values(tmp_path):
    raw = {"train": [{"id": "x1", "subject_id": 9, "study_id": 1, "report": "Possible pneumonia.",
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


def test_loader_joins_the_explicit_source_by_patient_and_study(tmp_path):
    raw = {"train": [{"id": "p9/s1/a", "subject_id": 9, "study_id": 1, "report": "r",
                      "image_path": ["p9/s1/a.jpg"], "Pneumonia": 0.0},
                     {"id": "p9/s2/b", "subject_id": 9, "study_id": 2, "report": "r",
                      "image_path": ["p9/s2/b.jpg"], "Pneumonia": 0.0}],
           "val": [], "test": []}
    src = tmp_path / "annotation.json"
    src.write_text(json.dumps(raw))
    explicit = {("9", "1"): {"pneumonia": 0.0}}                  # only study 1 is covered
    prov = {"name": "unit-test-source", "sha1": "0" * 40}
    a, b = load_chen_annotation(str(src), "", "mimic_cxr", explicit_labels=explicit,
                                label_source=prov)
    assert a.explicit_labels == {"pneumonia": 0.0}
    assert b.explicit_labels == {}                               # unresolved, not "negative"
    assert a.metadata["explicit_label_source"] == prov
    back = ManifestEntry.from_dict(json.loads(json.dumps(a.to_dict())))
    assert back == a                                              # the join survives the manifest round trip


def test_manifest_entry_rejects_unknown_label_value():
    with pytest.raises(ValueError, match="label"):
        make_entry(labels={"edema": 3.0})
    make_entry(labels={"edema": -1.0})                           # uncertain is a valid stored value
    with pytest.raises(ValueError, match="explicit"):
        make_entry(explicit_labels={"edema": 0.5})
    with pytest.raises(ValueError, match="explicit"):
        make_entry(explicit_labels={"cancer": 1.0})


# -- the nine label situations of the task ------------------------------------
def test_positive_label_backs_yes_and_binary_positive():
    e = entry({"pneumonia": 1.0})
    l = resolve(e, "pneumonia")
    assert (l.polarity, l.mention_status, l.label_available) == (LS.POSITIVE, LS.MENTIONED, True)
    assert LS.supervision_eligibility(l)["fact_qa"] == "YES"
    assert LS.supervision_eligibility(l)["binary"] == "positive"
    assert targets(e)["pneumonia"] == "YES"
    assert stored_label_fact(e, "pneumonia") == ("present", "mentioned")


def test_explicit_negative_label_backs_no_and_binary_negative():
    e = entry({"pneumonia": 0.0}, {"pneumonia": 0.0})
    l = resolve(e, "pneumonia")
    assert (l.polarity, l.mention_status, l.reason) == (
        LS.NEGATIVE, LS.NEGATED, LS.REASON_EXPLICIT_NEGATIVE)
    assert l.label_source == LS.SOURCE_EXPLICIT and l.has_explicit
    assert LS.supervision_eligibility(l)["fact_qa"] == "NO"
    assert LS.supervision_eligibility(l)["binary"] == "negative"
    assert targets(e)["pneumonia"] == "NO"
    assert stored_label_fact(e, "pneumonia") == ("absent", "absent")


def test_merged_zero_label_is_masked_and_never_negative():
    e = entry({"pneumonia": 0.0})                                # no explicit source (IU-like)
    l = resolve(e, "pneumonia")
    assert l.polarity == LS.UNKNOWN and l.reason == LS.REASON_MERGED_ZERO
    assert not l.label_available and l.label_source == LS.SOURCE_STORED_ONLY
    assert LS.supervision_eligibility(l) == {"fact_qa": None, "binary": None,
                                             "reason": LS.REASON_MERGED_ZERO}
    assert "pneumonia" not in targets(e)                         # v1 taught this cell as "NO"
    assert stored_label_fact(e, "pneumonia") == ("unknown", "unknown")


def test_unlabelled_cell_is_masked_and_distinct_from_negative():
    e = entry({"pneumonia": 0.0, "edema": 0.0}, {"pneumonia": 0.0, "edema": None})
    neg, unm = resolve(e, "pneumonia"), resolve(e, "edema")
    assert neg.polarity == LS.NEGATIVE and unm.polarity == LS.UNKNOWN
    # a blank official cell is NOT "unmentioned" (the labeler misses negations): it is unlabelled
    assert (unm.mention_status, unm.reason) == (LS.UNLABELLED, LS.REASON_NO_EXPLICIT_POLARITY)
    assert unm.has_explicit and unm.explicit_value is None
    assert LS.supervision_eligibility(unm)["fact_qa"] is None
    assert stored_label_fact(e, "edema") == ("unknown", "unknown")
    assert targets(e) == {"pneumonia": "NO"}


def test_uncertain_label_is_a_qa_target_but_never_a_binary_one():
    e = entry({"pneumonia": -1.0})
    l = resolve(e, "pneumonia")
    assert (l.polarity, l.reason) == (LS.UNCERTAIN, LS.REASON_UNCERTAIN)
    el = LS.supervision_eligibility(l)
    assert el["fact_qa"] == "UNCERTAIN" and el["binary"] is None
    assert LS.supervision_eligibility(l, include_uncertain=False)["fact_qa"] is None
    assert targets(e)["pneumonia"] == "UNCERTAIN"
    assert stored_label_fact(e, "pneumonia") == ("uncertain", "mentioned")


def test_missing_label_is_masked():
    e = entry({"pneumonia": None})
    l = resolve(e, "pneumonia")
    assert l.polarity == LS.UNKNOWN and l.reason == LS.REASON_NO_LABEL
    assert not l.label_available and l.label_source == LS.SOURCE_NONE
    assert "pneumonia" not in targets(e)


@pytest.mark.parametrize("stored,explicit", [(1.0, 0.0), (1.0, None), (-1.0, 1.0),
                                             (0.0, 1.0), (0.0, -1.0), (None, 1.0)])
def test_sources_that_disagree_mask_the_cell(stored, explicit):
    e = entry({"pneumonia": stored}, {"pneumonia": explicit})
    l = resolve(e, "pneumonia")
    assert l.polarity == LS.UNKNOWN and l.reason == LS.REASON_CONFLICT
    assert LS.supervision_eligibility(l)["fact_qa"] is None
    assert "pneumonia" not in targets(e)


def test_clinical_uncertainty_is_separate_from_evidence_availability():
    hedged = resolve(entry({"pneumonia": -1.0}), "pneumonia")
    assert hedged.polarity == LS.UNCERTAIN                     # a statement property
    assert hedged.evidence_availability == C.EVIDENCE_AVAILABLE  # the current image is there
    prior = EA.annotate_fact(make_fact(polarity="present", required_evidence="prior_image"))
    assert (prior.polarity, prior.evidence_availability) == ("present", C.EVIDENCE_UNAVAILABLE)
    unknown = EA.annotate_fact(make_fact(required_evidence="unknown"))   # claims "available" ...
    assert unknown.evidence_availability == C.EVIDENCE_UNKNOWN            # ... and stays Unknown
    from factroute.routing.evidence_state import evidence_state, gate_supervision
    g = gate_supervision(unknown, evidence_state(unknown))
    assert g["supervise"] is True                    # Unknown is never silently dropped


def test_historical_comparison_statement_needs_the_prior_image():
    temporal = "Pneumonia has improved compared to the prior radiograph."
    plain = "Pneumonia is present."
    assert EA.required_evidence(temporal, "pneumonia") == C.REQUIRED_EVIDENCE_PRIOR_IMAGE
    assert EA.required_evidence(plain, "pneumonia") == C.REQUIRED_EVIDENCE_CURRENT_IMAGE
    f = EA.annotate_fact(EA.set_required_evidence(
        make_fact(polarity="present"), temporal), has_prior_image=False)
    assert (f.polarity, f.evidence_availability) == ("present", C.EVIDENCE_UNAVAILABLE)


def test_multiple_facts_in_one_sentence_stay_separate_records():
    e = entry(report={"findings": "No focal consolidation, pleural effusion or pneumothorax.",
                      "impression": ""})
    facts = ReportMentionExtractor().extract(e)
    by = {f.entity: f for f in facts}
    assert {"consolidation", "pleural_effusion", "pneumothorax"} <= set(by)
    assert all((f.polarity, f.mention_status) == ("absent", "absent") for f in facts)
    assert len({f.fact_id for f in facts}) == len(facts)
    assert all(f.source_sentence == e.report["findings"] for f in facts)


def test_rule_parser_facts_are_candidates_not_supervision():
    e = entry(report={"findings": "There is a pleural effusion. No pneumothorax.", "impression": ""})
    facts = ReportMentionExtractor().extract(e)
    assert {f.label_source for f in facts} == {"rule_report_parser"}
    for f in facts:
        assert f.supervision == {"fact_qa": None, "binary": None,
                                 "reason": "rule_parser_unaudited"}
    contra = [make_fact(fact_id="a", entity="edema", polarity="present"),
              make_fact(fact_id="b", entity="edema", polarity="absent", mention_status="absent"),
              make_fact(fact_id="c", entity="fracture", polarity="present")]
    el = LS.rule_mention_eligibility(contra)
    assert el["a"]["reason"] == el["b"]["reason"] == "contradictory_mentions"
    assert el["c"]["reason"] == "rule_parser_unaudited"


def test_no_finding_is_never_derived_from_the_other_observations():
    with_pneumonia = entry({"no_finding": 1.0, "pneumonia": 1.0})
    without = entry({"no_finding": 1.0, "pneumonia": 0.0}, {"pneumonia": None})
    assert resolve(with_pneumonia, "no_finding") == resolve(without, "no_finding")
    merged = entry({"no_finding": 0.0, "pneumonia": 1.0})         # "abnormal elsewhere"
    l = resolve(merged, "no_finding")
    assert l.polarity == LS.UNKNOWN and l.reason == LS.REASON_MERGED_ZERO
    assert "no_finding" not in targets(merged)                    # never a complement, never a NO


# -- consumers ----------------------------------------------------------------
def test_condition_fact_extractor_records_provenance_and_eligibility(tmp_path):
    src = tmp_path / "annotation.json"
    src.write_text("{}")
    ex = ConditionFactExtractor(str(src))
    e = entry({"pneumonia": 0.0, "edema": -1.0}, {"pneumonia": 0.0})
    facts = {f.entity: f for f in ex.extract(e)}
    assert set(facts) == set(C.CONDITIONS)
    assert ex.provenance["label_semantics"]["-1.0"] == "uncertain"
    neg = facts["pneumonia"]
    assert (neg.polarity, neg.mention_status) == ("absent", "absent")
    assert neg.supervision["fact_qa"] == "NO" and neg.label_available
    assert neg.annotation_provenance["explicit_value"] == 0.0
    assert facts["fracture"].supervision == {"fact_qa": None, "binary": None,
                                             "reason": LS.REASON_NO_LABEL}
    assert facts["fracture"].annotation_provenance["explicit_value"] == "unavailable"
    assert FactRecord.from_dict(neg.to_dict()) == neg            # new fields round-trip


def test_statistics_count_cells_by_the_rule_that_fixed_them():
    e = entry({"pneumonia": -1.0, "edema": 1.0, "fracture": 0.0, "atelectasis": 0.0},
              {"fracture": 0.0, "atelectasis": None})
    st = dataset_statistics([e])["train"]
    assert st["label_distribution"]["pneumonia:uncertain_mention"] == 1
    assert st["label_distribution"]["edema:explicit_positive"] == 1
    assert st["label_distribution"]["fracture:explicit_negative"] == 1
    assert st["label_distribution"]["atelectasis:masked_no_explicit_polarity"] == 1
    assert st["label_distribution"]["lung_lesion:masked_no_label"] == 1     # no source at all
    assert st["n_studies_with_explicit_source"] == 1


def test_oracle_facts_assert_only_stated_polarities_and_guard_test():
    e = entry({"pneumonia": -1.0, "edema": 0.0, "fracture": 0.0, "no_finding": 1.0},
              {"fracture": 0.0})
    assert dict(oracle_facts(e)) == {"pneumonia": "uncertain", "fracture": "absent"}
    with pytest.raises(ValueError, match="diagnostic-only"):
        assert_diagnostic_only("test")
    assert assert_diagnostic_only("test", allow_test_diagnostic=True)["test_used"] is True
    assert assert_diagnostic_only("val")["diagnostic_only"] is True


def test_matched_pairs_take_the_negative_side_from_explicit_negatives_only():
    pos = entry({"pneumonia": 1.0, "no_finding": 0.0}, patient="p1", study="pos")
    explicit = entry({"pneumonia": 0.0}, {"pneumonia": 0.0}, patient="p2", study="neg")
    merged = entry({"pneumonia": 0.0}, {}, patient="p3", study="merged")
    pairs = matched_counterfactual_pairs([pos, explicit, merged], "pneumonia")
    assert [n.study_id for _, n in pairs] == ["neg"]              # the merged zero is not a negative image


# -- audit helpers -------------------------------------------------------------
def test_label_agreement_counts_contradictions():
    ok = entry({"pneumonia": 0.0}, {"pneumonia": None})
    bad = entry({"pneumonia": 1.0}, {"pneumonia": 0.0}, study="s2")
    none = entry({"pneumonia": 0.0}, study="s3")
    a = Src.label_agreement([ok, bad, none])
    assert (a["n_studies_with_explicit_source"], a["n_studies_without_explicit_source"]) == (2, 1)
    assert a["contradictions"] == 1 and a["joint"]["0.0|None"] == 1
    assert Src.expected_stored(None) == 0.0 and Src.expected_stored(-1.0) == -1.0


def test_split_provenance_cross_tabulates_without_guessing(tmp_path):
    e1, e2 = entry(study="a", split="train", metadata={"source_study_id": 1}), \
        entry(study="b", split="val", patient="p2", metadata={})
    p = Src.split_provenance([e1, e2], {"1": "validate"})
    assert p["n_without"] == 1 and not p["all_match"]
    assert p["cross_tab"] == {"train->val": 1}
    f = tmp_path / "split.csv"
    f.write_text("dicom_id,study_id,subject_id,split\na,1,9,train\nb,1,9,test\n")
    with pytest.raises(ValueError, match="both"):
        Src.load_official_split(str(f))
