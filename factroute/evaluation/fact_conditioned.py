"""Fact-conditioned report generation (task G) — a controlled INFERENCE experiment.

Arms for the same study, checkpoint and decoding:
  A_image                     image -> report
  B_image_predicted_facts     image -> predicted facts -> report
  C_image_oracle_facts        image + reference labels -> report (DIAGNOSTIC ONLY:
                              never a deployable method, test split needs an opt-in)
  D_predicted_facts_only      predicted facts -> report (no image)
  E_image_corrupted_facts     image + the predicted facts with every definite
                              polarity flipped (a robustness intervention, not a
                              valid clinical input)
  F_verify_revise             image -> report -> the model verifies each stated
                              finding against the image -> revised report (the
                              image stays in the prompt)

Errors are counted against the reference-report LABELS over the statements the
rule parser reads in a report (an unaudited instrument): every number is
agreement with report-derived labels read through rules, not image truth. The
verifier of arm F is the same model: it is not an independent source of truth,
and its own agreement with the labels is reported next to the transitions.
"""
from collections import Counter, defaultdict

import numpy as np

from .. import constants as C
from ..data import label_semantics as LS
from ..data.claim_text import render_claim
from ..data.pair_builder import REPORT_INSTRUCTION, fact_question
from ..data.report_parser import parse_report
from ..models.verifier import FACT_OPTIONS, VERDICT_OPTIONS
from .nlg_metrics import nlg_metrics

ARMS = ("A_image", "B_image_predicted_facts", "C_image_oracle_facts", "D_predicted_facts_only",
        "E_image_corrupted_facts", "F_verify_revise")
DEFINITE = (LS.POSITIVE, LS.NEGATIVE)
FLIP = {LS.POSITIVE: LS.NEGATIVE, LS.NEGATIVE: LS.POSITIVE, LS.UNCERTAIN: LS.UNCERTAIN}
MIN_REPORT_WORDS = 5
REVISE_INSTRUCTION = (
    "You are a radiologist revising a draft findings section. For every statement that the "
    "verification marked CONTRADICTED or INSUFFICIENT, correct it or remove it. Keep every "
    "statement that was not flagged. Write the revised findings section for the provided image."
)


# ------------------------------------------------------------------ facts
def predict_facts(backbone, images, observations=C.CONDITIONS):
    """{observation: answer} from the model's whole-answer sequence scores."""
    out = {}
    for obs in observations:
        r = backbone.score_candidates(fact_question(obs), images, candidates=list(FACT_OPTIONS))
        out[obs] = {"answer": r["candidates"][r["argmax"]], "probabilities": r["probabilities"],
                    "log_prob": r["log_prob"]}
    return out


def answer_to_polarity(answer):
    return {"YES": LS.POSITIVE, "NO": LS.NEGATIVE, "UNCERTAIN": LS.UNCERTAIN}[answer]


def oracle_facts(entry):
    """Reference labels with a stated polarity (never `no_finding`, never unknown)."""
    return {l.entity: l.polarity for l in LS.labelled_cells(entry)
            if l.polarity in DEFINITE and l.entity != "no_finding"}


def facts_block(facts, source):
    lines = [f"- {obs.replace('_', ' ')}: {pol}" for obs, pol in sorted(facts.items())]
    return (f"Structured findings ({source}):\n" + "\n".join(lines) +
            "\nWrite the findings section using ONLY these facts.")


def corrupt_facts(facts):
    """Every definite polarity flipped; uncertain stays."""
    return {k: FLIP.get(v, v) for k, v in facts.items()}


# ---------------------------------------------------- statements and errors
def report_statements(text):
    """{observation: stated polarity} read with the rule parser; a finding asserted
    both present and absent counts as present."""
    mentions, _ = parse_report(text or "")
    out = {}
    for m in mentions:
        if m["polarity"] == C.POLARITY_PRESENT:
            out[m["cond"]] = LS.POSITIVE
        elif m["polarity"] == C.POLARITY_ABSENT and m["cond"] not in out:
            out[m["cond"]] = LS.NEGATIVE
    return out


def label_cells(entry):
    return {l.entity: l for l in LS.labelled_cells(entry)}


def statement_errors(statements, cells):
    """Over the observations with a DEFINITE reference label:
    correct (stated with that polarity) / wrong (stated with the other) /
    omitted (positive in the reference, not stated)."""
    correct, wrong, omitted = [], [], []
    for obs, lab in cells.items():
        if lab.polarity not in DEFINITE:
            continue
        stated = statements.get(obs)
        if stated is None:
            if lab.polarity == LS.POSITIVE:
                omitted.append(obs)
        elif stated == lab.polarity:
            correct.append(obs)
        else:
            wrong.append(obs)
    return {"correct": correct, "wrong": wrong, "omitted": omitted}


def is_abstention(text):
    mentions, _ = parse_report(text or "")
    return len((text or "").split()) < MIN_REPORT_WORDS or not mentions


def safeguard_metrics(text, cells):
    """A shorter or emptier report is never a better method on its own: every
    factuality number travels with recall, omission, length and abstention."""
    st = report_statements(text)
    err = statement_errors(st, cells)
    positives = [o for o, l in cells.items() if l.polarity == LS.POSITIVE]
    return {"n_words": len((text or "").split()), "abstention": is_abstention(text),
            "n_statements": len(st), "n_correct": len(err["correct"]),
            "n_wrong": len(err["wrong"]), "n_omitted": len(err["omitted"]),
            "finding_recall": round(len([o for o in positives if st.get(o) == LS.POSITIVE])
                                    / len(positives), 4) if positives else None,
            "omission_rate": round(len(err["omitted"]) / len(positives), 4) if positives else None,
            "statement_error_rate": round(len(err["wrong"]) / max(len(st), 1), 4),
            "n_positive_reference": len(positives)}


def transition_matrix(before, after, cells):
    """Statement-level transitions of one revision, over definite-label observations:
    repaired (wrong -> right), damaged (right -> wrong), unchanged errors, kept
    correct, newly stated, dropped."""
    t = Counter()
    for obs, lab in cells.items():
        if lab.polarity not in DEFINITE:
            continue
        b, a = before.get(obs), after.get(obs)
        b_ok, a_ok = (b == lab.polarity), (a == lab.polarity)
        if b is not None and a is not None:
            if b_ok and not a_ok:
                t["damaged"] += 1
            elif not b_ok and a_ok:
                t["repaired"] += 1
            elif b_ok and a_ok:
                t["kept_correct"] += 1
            else:
                t["unchanged_error"] += 1
        elif b is None and a is not None:
            t["newly_stated_correct" if a_ok else "newly_stated_wrong"] += 1
        elif b is not None and a is None:
            t["dropped_correct" if b_ok else "dropped_wrong"] += 1
    return dict(t)


# ------------------------------------------------------------- arm F pieces
def verify_statements(backbone, images, statements):
    """The model verifies each stated finding against the image: [{observation,
    stated, verdict, probabilities}]."""
    out = []
    for obs, pol in sorted(statements.items()):
        r = backbone.score_candidates(render_claim(obs, C.POLARITY_PRESENT if pol == LS.POSITIVE
                                                   else C.POLARITY_ABSENT),
                                      images, candidates=list(VERDICT_OPTIONS))
        out.append({"observation": obs, "stated": pol, "verdict": r["candidates"][r["argmax"]],
                    "probabilities": r["probabilities"]})
    return out


def flagged_block(verifications):
    lines = [f"- {v['observation'].replace('_', ' ')} stated as {v['stated']}: {v['verdict']}"
             for v in verifications if v["verdict"] != "SUPPORTED"]
    return ("Verification of the draft against the image:\n" + ("\n".join(lines) if lines else
            "- no statement flagged"))


# -------------------------------------------------------------- the runner
def run_arms(backbone, entry, images, arms=ARMS, allow_oracle_on_test=False, log=None):
    """Run the requested arms for ONE study -> {arm: result dict}."""
    cells = label_cells(entry)
    unknown = set(arms) - set(ARMS)
    if unknown:
        raise ValueError(f"unknown arms {sorted(unknown)}; choose from {ARMS}")
    arms = tuple(a for a in ARMS if a in arms)
    if "C_image_oracle_facts" in arms and entry.split == "test" and not allow_oracle_on_test:
        raise ValueError("oracle facts on the test split are diagnostic-only: pass "
                         "allow_oracle_on_test=True and label every output diagnostic_only")
    out = {}

    def generate(images_, text, **tag):
        pred = backbone.generate_report({"images": [images_], "texts": [text]},
                                        max_new_tokens=256)[0]
        return {"prediction": pred, **safeguard_metrics(pred, cells), **tag}

    if "A_image" in arms:
        out["A_image"] = generate(images, REPORT_INSTRUCTION)
    predicted = None
    if any(a in arms for a in ("B_image_predicted_facts", "D_predicted_facts_only",
                               "E_image_corrupted_facts")):
        pf = predict_facts(backbone, images)
        # only DEFINITE answers enter the fact block; an UNCERTAIN answer states
        # nothing and would just fill the prompt (all 14 answers are kept below)
        predicted = {obs: answer_to_polarity(v["answer"]) for obs, v in pf.items()
                     if v["answer"] in ("YES", "NO")}
        audit = {"facts": predicted, "answers": {obs: v["answer"] for obs, v in pf.items()}}
        if "B_image_predicted_facts" in arms:
            out["B_image_predicted_facts"] = generate(images, facts_block(predicted, "predicted"),
                                                      **audit)
        if "D_predicted_facts_only" in arms:
            out["D_predicted_facts_only"] = generate([], facts_block(predicted, "predicted"),
                                                     **audit)
        if "E_image_corrupted_facts" in arms:
            flipped = corrupt_facts(predicted)
            out["E_image_corrupted_facts"] = generate(images, facts_block(flipped, "predicted"),
                                                      **{**audit, "facts": flipped})
    if "C_image_oracle_facts" in arms:
        out["C_image_oracle_facts"] = generate(images, facts_block(oracle_facts(entry), "oracle"),
                                               facts=oracle_facts(entry),
                                               diagnostic_only=True, test_used=entry.split == "test")
    if "F_verify_revise" in arms:
        draft = out.get("A_image") or generate(images, REPORT_INSTRUCTION)
        statements = report_statements(draft["prediction"])
        verifications = verify_statements(backbone, images, statements)
        prompt = (f"Draft findings:\n{draft['prediction']}\n\n{flagged_block(verifications)}\n\n"
                  f"{REVISE_INSTRUCTION}")
        revised = generate(images, prompt, verifications=verifications,
                           verifier_agreement=verifier_agreement(verifications, cells))
        revised["transition"] = transition_matrix(statements,
                                                  report_statements(revised["prediction"]), cells)
        revised["draft_prediction"] = draft["prediction"]
        out["F_verify_revise"] = revised
    return out


def verifier_agreement(verifications, cells):
    """How often the model's own verdict agrees with the reference label: the
    verifier of arm F is not an independent source of medical truth."""
    agree = flag = n = 0
    for v in verifications:
        lab = cells[v["observation"]]
        if lab.polarity not in DEFINITE:
            continue
        n += 1
        stated_ok = v["stated"] == lab.polarity
        agree += int(int(stated_ok) == int(v["verdict"] == "SUPPORTED"))
        flag += int(v["verdict"] != "SUPPORTED")
    return {"n_verified": n, "agreement_with_label": round(agree / n, 4) if n else None,
            "flag_rate": round(flag / n, 4) if n else None}


# ---------------------------------------------------------------- summary
def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(float(np.mean(xs)), 4) if xs else None


def summarize(results, references):
    """results: [{study_id, arm: result}] (one dict per study); references: the
    reference findings, aligned with results -> {arm: metrics}."""
    by_arm = defaultdict(list)
    for r in results:
        for arm, res in r.items():
            if arm in ARMS:
                by_arm[arm].append(res)
    out = {"n_studies": len(results), "arms": {}}
    for arm in ARMS:
        rs = by_arm.get(arm)
        if not rs:
            out["arms"][arm] = {"status": "NOT_RUN"}
            continue
        hyps = [r["prediction"] for r in rs]
        block = {
            "status": "OK", "n": len(rs),
            "abstention_rate": _mean([float(r["abstention"]) for r in rs]),
            "mean_words": _mean([r["n_words"] for r in rs]),
            "finding_recall": _mean([r["finding_recall"] for r in rs]),
            "omission_rate": _mean([r["omission_rate"] for r in rs]),
            "statement_error_rate": _mean([r["statement_error_rate"] for r in rs]),
            "mean_statements": _mean([r["n_statements"] for r in rs]),
            "nlg": nlg_metrics(hyps, references),
        }
        if arm == "C_image_oracle_facts":
            block["diagnostic_only"] = True
        if arm == "F_verify_revise":
            tot = Counter()
            for r in rs:
                tot.update(r["transition"])
            block["transition_totals"] = dict(tot)
            block["verifier_agreement"] = _mean([r["verifier_agreement"]["agreement_with_label"]
                                                 for r in rs])
            block["verifier_flag_rate"] = _mean([r["verifier_agreement"]["flag_rate"] for r in rs])
        out["arms"][arm] = block
    out["notes"] = ["statements are read with the rule parser (unaudited instrument);",
                    "errors are against report-derived reference LABELS, not image truth;",
                    "a shorter report is not a better method: read recall and abstention first;",
                    "the arm-F verifier is the same model, not an independent source"]
    return out


__all__ = ["ARMS", "REVISE_INSTRUCTION", "predict_facts", "answer_to_polarity", "oracle_facts",
           "facts_block", "corrupt_facts", "report_statements", "statement_errors",
           "is_abstention", "safeguard_metrics", "transition_matrix", "verify_statements",
           "flagged_block", "run_arms", "verifier_agreement", "summarize"]
