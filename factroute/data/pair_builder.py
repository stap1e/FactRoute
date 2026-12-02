"""Pair builder: (entry, facts) -> task instances for the four task types.

  report_sft      image(s) -> findings text            (B1..B5 report loss)
  text_only       instruction only -> findings         (B6 language prior)
  fact_prediction image + condition query -> YES/NO/UNCERTAIN   (9.2 generative)
  verification    image + candidate fact -> SUPPORTED/CONTRADICTED/INSUFFICIENT

Every instance keeps its study_id so cluster bootstrap and leakage checks can
group by study. Instances never contain the target report as model input.

Label semantics (data.label_semantics, task A): a fact-QA target is built only
from a cell that is ELIGIBLE for it — YES from a positive label, NO from an
EXPLICIT negative, UNCERTAIN from a hedged mention. Unlabelled, merged-zero,
unlabelled-source and conflicting cells yield no instance: v1 taught every
stored 0.0 as "NO" (97% of those cells carry no labeler polarity at all).
"""
from .. import constants as C
from . import label_semantics as LS
from .claim_text import render_claim
from .verification_candidates import build_verification_candidates

# Standardized medical question per observation (task D). The SAME text is used
# for training (B2 / B7), for the M0 fact scoring and for the probe prompts, so a
# difference between two readouts is never a prompt difference. A question names
# the three option words and nothing about the study: no label, no report text.
FACT_QUESTIONS = {
    "enlarged_cardiomediastinum": "is the cardiomediastinal silhouette enlarged",
    "cardiomegaly": "is the heart enlarged",
    "lung_opacity": "is a lung opacity visible",
    "lung_lesion": "is a lung lesion such as a mass or nodule visible",
    "edema": "is pulmonary edema visible",
    "consolidation": "is a consolidation visible",
    "pneumonia": "is pneumonia visible",
    "atelectasis": "is atelectasis visible",
    "pneumothorax": "is a pneumothorax visible",
    "pleural_effusion": "is a pleural effusion visible",
    "pleural_other": "is another pleural abnormality such as pleural thickening, "
                     "calcification or plaque visible",
    "fracture": "is a fracture visible",
    "support_devices": "is a support device such as a tube, line or catheter visible",
    "no_finding": "is the chest X-ray free of acute abnormality",
}
FACT_QA_PREFIX = "Based only on the supplied radiograph, "
FACT_QA_SUFFIX = " Answer with exactly one word: YES, NO, or UNCERTAIN."
FACT_ANSWERS = ("YES", "NO", "UNCERTAIN")


def fact_question(entity):
    """The standardized question of one observation."""
    return FACT_QA_PREFIX + FACT_QUESTIONS[entity] + "?" + FACT_QA_SUFFIX


REPORT_INSTRUCTION = (
    "You are a radiologist. Write the findings section of a chest X-ray report "
    "for the provided image(s)."
)
TEXT_ONLY_INSTRUCTION = (
    "Write a plausible findings section of a chest X-ray report. "
    "No image is provided."
)

VERDICT_WORD = {
    C.VERDICT_SUPPORTED: "SUPPORTED",
    C.VERDICT_CONTRADICTED: "CONTRADICTED",
    C.VERDICT_INSUFFICIENT: "INSUFFICIENT",
}


def build_instances(entries, task, facts_by_study=None, split=None):
    """Returns a list of instance dicts (task-specific keys)."""
    if split is not None:
        entries = [e for e in entries if e.split == split]
    out = []
    for e in entries:
        base = {"dataset": e.dataset, "study_id": e.study_id, "split": e.split,
                "image_paths": list(e.image_paths), "views": list(e.views)}
        if task == "report_sft":
            if not e.report["findings"]:
                continue
            out.append({**base, "task": task, "instruction": REPORT_INSTRUCTION,
                        "reference": e.report["findings"]})
        elif task == "text_only":
            if not e.report["findings"]:
                continue
            out.append({**base, "task": task, "image_paths": [],
                        "instruction": TEXT_ONLY_INSTRUCTION,
                        "reference": e.report["findings"]})
        elif task == "fact_prediction":
            for cond in C.CONDITIONS:
                lab = LS.resolve_label(e, cond)
                target = LS.supervision_eligibility(lab)["fact_qa"]
                if target is None:
                    continue                # masked: no polarity / merged zero / no label / conflict
                out.append({**base, "task": task, "condition": cond,
                            "question": fact_question(cond),
                            "target": target, "label_state": lab.polarity,
                            "label_value": e.labels.get(cond),
                            "label_source": lab.label_source,
                            "supervision_reason": LS.supervision_eligibility(lab)["reason"]})
        elif task == "verification":
            if facts_by_study is None:
                raise ValueError("verification needs facts_by_study")
            facts = facts_by_study.get(e.study_id, [])
            for cand in build_verification_candidates(facts):
                out.append({**base, "task": "verification",
                            **cand,
                            "claim": render_claim(cand["entity"], cand["claim_polarity"],
                                                  cand["laterality"]),
                            "target": VERDICT_WORD[cand["verdict"]]})
        else:
            raise ValueError(f"unknown task '{task}'")
    return out


def group_by_study(instances):
    g = {}
    for inst in instances:
        g.setdefault(inst["study_id"], []).append(inst)
    return g
