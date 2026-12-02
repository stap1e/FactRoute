"""Evaluation infrastructure: fact-conditioned generation (task G), the
hallucination taxonomy, independent image-level labels and the human audit
sample of the rule parser (task H). Fake backbones, synthetic reports."""
import importlib.util
import json
import os

import pytest

from conftest import make_entry
from factroute import constants as C
from factroute.data import label_semantics as LS
from factroute.evaluation import fact_conditioned as FC
from factroute.evaluation import hallucination_taxonomy as HT
from factroute.evaluation import independent_labels as IL
from factroute.utils.config import REPO_ROOT

PNEU, EFF, EDE = "pneumonia", "pleural_effusion", "edema"


def study(sid="s1", split="val", explicit=None):
    explicit = explicit if explicit is not None else {PNEU: 1.0, EFF: 0.0, EDE: None}
    stored = {c: (0.0 if v is None else v) for c, v in explicit.items()}
    return make_entry(split=split, study=sid, labels=stored, explicit_labels=dict(explicit),
                      report={"findings": "There is a pneumonia. No pleural effusion.", "impression": ""})


# ------------------------------------------------------------------ task G
class FakeBackbone:
    """Answers every fact question with the study's labels (a perfect predictor);
    reports follow the prompt's structured block; the verifier SUPPORTs present
    statements and CONTRADICTs absent ones."""

    def __init__(self):
        self.prompts = []

    def score_candidates(self, question, images, candidates):
        if "SUPPORTED" in candidates:                     # verification readout of the fake
            arg = 1 if "There is no" in question else 0  # absent claims contradicted, present supported
        else:
            obs = next((o for o in ("pneumonia", "pleural effusion", "edema") if o in question), None)
            answer = {"pneumonia": "YES", "pleural effusion": "NO"}.get(obs, "UNCERTAIN")
            arg = list(candidates).index(answer)
        probs = [0.05] * len(candidates)
        probs[arg] = 1 - 0.05 * (len(candidates) - 1)
        return {"candidates": list(candidates), "probabilities": probs,
                "log_prob": list(probs), "argmax": arg}

    def generate_report(self, batch, max_new_tokens=256):
        text, images = batch["texts"][0], batch["images"][0]
        self.prompts.append((text, len(images)))
        if "Structured findings (oracle)" in text:
            return ["There is a pneumonia. No pleural effusion. No edema."]
        if "Structured findings (predicted)" in text:
            return ["There is a pneumonia. No pleural effusion."] if "pneumonia: positive" in text \
                else ["There is no pneumonia. There is a pleural effusion."]
        if "Draft findings" in text:
            return ["There is a pneumonia. There is a pleural effusion."]   # repairs one, damages nothing
        return ["There is no pneumonia. There is a pleural effusion."]      # the draft: both wrong


def test_fact_conditioned_arms_and_their_guards():
    bb = FakeBackbone()
    e = study()
    res = FC.run_arms(bb, e, [object()], arms=FC.ARMS)
    assert set(res) == set(FC.ARMS)
    assert res["A_image"]["n_wrong"] == 2 and res["A_image"]["finding_recall"] == 0.0
    assert res["B_image_predicted_facts"]["n_correct"] == 2 and res["B_image_predicted_facts"]["finding_recall"] == 1.0
    assert res["C_image_oracle_facts"]["diagnostic_only"] is True
    assert res["D_predicted_facts_only"]["facts"] == {PNEU: LS.POSITIVE, EFF: LS.NEGATIVE}
    assert res["D_predicted_facts_only"]["answers"][EDE] == "UNCERTAIN"      # kept for the audit
    assert res["E_image_corrupted_facts"]["facts"] == {PNEU: LS.NEGATIVE, EFF: LS.POSITIVE}
    f = res["F_verify_revise"]
    assert f["transition"]["repaired"] == 1 and f["transition"].get("damaged", 0) == 0
    assert f["transition"]["unchanged_error"] == 1      # the wrongly SUPPORTed effusion stays
    assert f["verifier_agreement"]["agreement_with_label"] is not None
    assert f["draft_prediction"] == res["A_image"]["prediction"]
    d_only = [p for p in bb.prompts if "Structured findings (predicted)" in p[0]]
    assert any(n == 0 for _, n in d_only) and any(n == 1 for _, n in d_only)   # D: no image
    assert all(n == 1 for t, n in bb.prompts if "Draft findings" in t)         # F: image kept
    with pytest.raises(ValueError, match="diagnostic-only"):
        FC.run_arms(FakeBackbone(), study(split="test"), [], arms=("C_image_oracle_facts",))
    ok = FC.run_arms(FakeBackbone(), study(split="test"), [], arms=("C_image_oracle_facts",),
                     allow_oracle_on_test=True)
    assert ok["C_image_oracle_facts"]["test_used"] is True
    with pytest.raises(ValueError, match="unknown arms"):
        FC.run_arms(FakeBackbone(), e, [], arms=("Z",))


def test_statement_accounting_and_safeguards():
    e = study()
    cells = FC.label_cells(e)
    st = FC.report_statements("There is a pneumonia. No pleural effusion.")
    assert st == {PNEU: LS.POSITIVE, EFF: LS.NEGATIVE}
    assert FC.statement_errors(st, cells) == {"correct": [PNEU, EFF], "wrong": [], "omitted": []}
    bad = FC.report_statements("There is no pneumonia. There is a pleural effusion.")
    assert FC.statement_errors(bad, cells) == {"correct": [], "wrong": [PNEU, EFF], "omitted": []}
    short = FC.safeguard_metrics("None.", cells)
    assert short["abstention"] is True and short["omission_rate"] == 1.0   # never "better by silence"
    assert FC.safeguard_metrics("There is a large pneumonia in the right lung.", cells)["abstention"] is False
    t = FC.transition_matrix({PNEU: LS.NEGATIVE, EFF: LS.NEGATIVE}, {PNEU: LS.POSITIVE, EFF: LS.NEGATIVE},
                             cells)
    assert t == {"repaired": 1, "kept_correct": 1}          # zero counts are omitted
    t2 = FC.transition_matrix({}, {PNEU: LS.POSITIVE}, {PNEU: cells[PNEU]})
    assert t2 == {"newly_stated_correct": 1}
    assert FC.corrupt_facts({PNEU: LS.POSITIVE, EFF: LS.UNCERTAIN}) == {PNEU: LS.NEGATIVE, EFF: LS.UNCERTAIN}
    assert FC.oracle_facts(study(explicit={"no_finding": 1.0, PNEU: 1.0})) == {PNEU: LS.POSITIVE}
    v = FC.verify_statements(FakeBackbone(), [], {PNEU: LS.POSITIVE, EFF: LS.NEGATIVE})
    assert {x["observation"]: x["verdict"] for x in v} == {PNEU: "SUPPORTED", EFF: "CONTRADICTED"}
    assert "CONTRADICTED" in FC.flagged_block(v) and "pneumonia" not in FC.flagged_block(v)


def test_factgen_summary_marks_unrun_arms_and_keeps_safeguards():
    e = study()
    res = FC.run_arms(FakeBackbone(), e, [object()], arms=("A_image", "B_image_predicted_facts",
                                                            "F_verify_revise"))
    s = FC.summarize([res], [e.report["findings"]])
    assert s["arms"]["C_image_oracle_facts"] == {"status": "NOT_RUN"}
    a, b = s["arms"]["A_image"], s["arms"]["B_image_predicted_facts"]
    assert a["finding_recall"] == 0.0 and b["finding_recall"] == 1.0
    assert {"abstention_rate", "mean_words", "omission_rate", "statement_error_rate", "nlg"} <= set(a)
    assert s["arms"]["F_verify_revise"]["transition_totals"]["repaired"] == 1
    assert s["notes"] and "unaudited" in s["notes"][0]


# ------------------------------------------------------------ hallucination taxonomy
def test_taxonomy_reports_only_measurable_categories_separately():
    e = study()
    rep = ("Pneumonia has improved compared to the prior study. Known pneumonia. "
           "There is a pleural effusion.")
    t = HT.hallucination_taxonomy(rep, e)
    c = t["counts"]
    assert c["unsupported_historical_comparison"] == 1 and c["unsupported_clinical_history_claim"] == 1
    assert c["false_positive_finding"] == 1 and c["incorrect_negated_finding"] == 0
    assert c["clinically_relevant_omission"] == 0          # pneumonia is asserted
    assert set(c) == set(HT.MEASURABLE)
    assert set(t["not_measurable"]) == {"incorrect_anatomical_location", "incorrect_laterality",
                                        "incorrect_severity_or_attribute",
                                        "unsupported_diagnostic_certainty"}
    t2 = HT.hallucination_taxonomy("There is no pneumonia.", e)
    assert t2["counts"]["incorrect_negated_finding"] == 1 and t2["counts"]["clinically_relevant_omission"] == 1
    unk = HT.hallucination_taxonomy("There is a fracture.", e)              # label unknown
    assert unk["n_unverifiable_statements"] == 1 and sum(unk["counts"].values()) == 1  # only the omission
    agg = HT.aggregate([t, t2])
    assert agg["n_reports"] == 2 and agg["totals"]["false_positive_finding"] == 1
    assert agg["per_generated_statement"]["false_positive_finding"] is not None
    assert HT.aggregate([]) == {"n_reports": 0}


# ---------------------------------------------------- independent labels
def test_independent_labels_view_match_and_evaluation_only(tmp_path):
    doc = {"annotations": [
        {"study_id": "s1", "dataset": "mimic_cxr", "source": "radiologist panel",
         "labels": {PNEU: "absent", EFF: "present"}, "views": ["PA"]},
        {"study_id": "s2", "dataset": "mimic_cxr", "source": "radiologist panel",
         "labels": {PNEU: "unknown"}}]}
    p = tmp_path / "labels.json"
    p.write_text(json.dumps(doc))
    anns = IL.load_independent_labels(str(p))
    e = study("s1")                                           # views ["PA"] by default
    assert IL.view_compatible(e, anns["s1"]) and IL.view_compatible(e, anns["s2"])
    lat = make_entry(study="s1", views=["AP"])
    assert not IL.view_compatible(lat, anns["s1"])
    r = IL.evaluate_statements({PNEU: "present", EFF: "present"}, anns["s1"])
    assert r == {"correct": [EFF], "wrong": [PNEU], "unverifiable": []}
    assert IL.evaluate_statements({PNEU: "present"}, anns["s2"])["unverifiable"] == [PNEU]
    summ = IL.evaluate_reports([{"study_id": "s1", "statements": {PNEU: "present", EFF: "present"}},
                                {"study_id": "lat", "statements": {PNEU: "present"}}],
                               [e, make_entry(study="lat", views=["AP"])],
                               {**anns, "lat": IL.IndependentAnnotation("lat", "mimic_cxr", "x",
                                                                        {PNEU: "absent"}, views=["PA"])})
    assert summ["n_wrong"] == 1 and summ["n_correct"] == 1 and summ["n_skipped_view_mismatch"] == 1
    assert summ["statement_accuracy"] == 0.5
    with pytest.raises(ValueError):
        IL.IndependentAnnotation("s", "mimic_cxr", "src", {"cancer": "present"})
    with pytest.raises(ValueError):
        IL.assert_evaluation_only("training")
    assert IL.availability("mimic_cxr", {"resolved_paths": {}})["status"] == "UNAVAILABLE"


# ---------------------------------------------------- parser audit sample
def _audit_module():
    spec = importlib.util.spec_from_file_location(
        "factroute_parser_audit", os.path.join(REPO_ROOT, "scripts", "prepare_parser_audit.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_parser_audit_sample_is_stratified_reproducible_and_left_to_humans():
    audit = _audit_module()
    entries = []
    for i in range(60):
        text = ["There is a pneumonia.", "No pneumothorax.", "Possible edema.", "Lungs are clear."][i % 4]
        entries.append(make_entry(study=f"s{i}", labels={"no_finding": 0.0},
                                  report={"findings": text, "impression": ""}))
    rows, info = audit.draw_sample(entries, n=30, seed=3)
    again, _ = audit.draw_sample(entries, n=30, seed=3)
    assert rows == again and 25 <= len(rows) <= 30
    assert set(info["sampled_by_stratum"]) == {"absent|absent", "present|mentioned", "uncertain|mentioned"}
    assert all(r[c] == "" for r in rows for c in audit.REVIEWER_COLUMNS)      # nothing simulated
    assert all(r["label_source_polarity"] == "unknown" for r in rows)
    pending = audit.score_sample(rows)
    assert pending["status"] == "PENDING" and pending["n_reviewed"] == 0
    filled = [{**r, "reviewer_polarity": r["parser_polarity"]} for r in rows]
    scored = audit.score_sample(filled)
    assert scored["status"] == "SCORED" and scored["parser_precision"] == 1.0
    half = [{**r, "reviewer_polarity": "not_a_mention" if "pneumonia" in r["sentence"]
             else r["parser_polarity"]} for r in rows]
    assert audit.score_sample(half)["parser_precision"] < 1.0
    with pytest.raises(SystemExit):
        audit.score_sample([{**rows[0], "reviewer_polarity": "maybe"}])
    assert audit.draw_sample([], n=10) == ([], {})
