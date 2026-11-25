"""Verification candidate construction (review CR-05; spec §9.4).

v1: zero SUPPORTED examples, every CONTRADICTED claim read as the positive
statement of a finding the report supports, negated mentions skipped, and the
verdict readable off the claim text.
"""
import pytest

from conftest import make_entry, make_fact
from factroute import constants as C
from factroute.data.verification_candidates import (build_verification_candidates,
                                                    reference_polarity, text_shortcut_audit)
from factroute.data.claim_text import render_claim
from factroute.data.pair_builder import build_instances


def fact(entity, polarity, laterality=None, mention=None):
    return make_fact(entity=entity, polarity=polarity, laterality=laterality,
                     mention_status=mention or ("mentioned" if polarity != "absent" else "absent"))


def test_claim_text_asserts_its_labelled_polarity():
    assert render_claim("pleural_effusion", "present").startswith("The X-ray shows a pleural effusion.")
    assert render_claim("pleural_effusion", "absent").startswith("There is no pleural effusion.")
    assert render_claim("pleural_effusion", "present", "right").startswith(
        "The X-ray shows a pleural effusion on the right.")
    assert render_claim("pleural_other", "absent").startswith("There is no other pleural abnormality.")
    for entity in ("lung_opacity", "support_devices", "no_finding"):
        for pol in ("present", "absent"):
            assert "_" not in render_claim(entity, pol)            # no raw snake_case keys
    with pytest.raises(ValueError):
        render_claim("edema", "uncertain")                         # a hedged claim has no truth value


def test_true_and_flipped_claims_for_present_fact():
    cands = build_verification_candidates([fact("pneumothorax", "present")])
    by = {c["candidate_type"]: c for c in cands}
    assert by["true_claim"]["verdict"] == C.VERDICT_SUPPORTED
    assert by["polarity_flip"]["verdict"] == C.VERDICT_CONTRADICTED
    assert by["polarity_flip"]["claim_polarity"] == "absent"       # v1 kept "present"


def test_negated_mentions_participate():
    cands = {c["candidate_type"]: c for c in
             build_verification_candidates([fact("pneumonia", "absent", mention="absent")])}
    assert cands["true_claim"]["claim_polarity"] == "absent"
    assert cands["polarity_flip"]["claim_polarity"] == "present"
    assert cands["polarity_flip"]["verdict"] == C.VERDICT_CONTRADICTED


def test_hedged_reference_is_insufficient_for_both_claims():
    cands = build_verification_candidates([fact("edema", "uncertain")])
    assert {c["verdict"] for c in cands} == {C.VERDICT_INSUFFICIENT}
    assert {c["claim_polarity"] for c in cands} == {"present", "absent"}


def test_laterality_swap_is_decided_only_by_a_same_side_reference():
    left = fact("pleural_effusion", "present", "left")
    swap = {c["candidate_type"]: c for c in build_verification_candidates([left])}["laterality_swap"]
    assert (swap["laterality"], swap["verdict"]) == ("right", C.VERDICT_INSUFFICIENT)
    both = build_verification_candidates([left, fact("pleural_effusion", "present", "right")])
    swap2 = [c for c in both if c["candidate_type"] == "laterality_swap"
             and c["original_laterality"] == "left"][0]
    assert swap2["verdict"] == C.VERDICT_SUPPORTED
    # a general ("no laterality") statement decides any side
    assert reference_polarity([fact("pleural_effusion", "absent")], "pleural_effusion", "left") == "absent"
    # but a lateralised statement never decides the other side
    assert reference_polarity([left], "pleural_effusion", "right") is None


def test_built_instances_have_all_three_classes_and_no_text_shortcut():
    reports = ["There is a pleural effusion. No pneumothorax.",        # effusion present
               "There is no pleural effusion.",                        # effusion absent
               "Possible pleural effusion."]                           # effusion hedged
    studies, facts_by_study = [], {}
    for i, text in enumerate(reports):
        e = make_entry(study=f"s{i}", patient=f"p{i}",
                       report={"findings": text, "impression": ""})
        from factroute.data.report_parser import parse_report
        studies.append(e)
        facts_by_study[e.study_id] = [
            make_fact(fact_id=f"s{i}:{m['cond']}", study_id=e.study_id, entity=m["cond"],
                      polarity=m["polarity"], mention_status=m["mention_status"],
                      laterality=m["laterality"], source_sentence=m["sentence"])
            for m in parse_report(text)[0]]
    inst = build_instances(studies, "verification", facts_by_study)
    verdicts = {i["verdict"] for i in inst}
    assert verdicts == {C.VERDICT_SUPPORTED, C.VERDICT_CONTRADICTED, C.VERDICT_INSUFFICIENT}
    by_claim = {}
    for i in inst:
        by_claim.setdefault(i["claim"], set()).add(i["verdict"])
    effusion_positive = next(c for c in by_claim if c.startswith("The X-ray shows a pleural effusion"))
    assert by_claim[effusion_positive] == verdicts                 # the text alone decides nothing
    audit = text_shortcut_audit(inst)
    assert audit["text_only_accuracy_ceiling"] < 1.0
    assert all(i["target"] in ("SUPPORTED", "CONTRADICTED", "INSUFFICIENT") for i in inst)
    assert all(i["verdict"] == i["target"].lower().replace("insufficient", "insufficient_evidence")
               for i in inst)
