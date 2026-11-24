"""Pair builder: (entry, facts) -> task instances for the four task types.

  report_sft      image(s) -> findings text            (B1..B5 report loss)
  text_only       instruction only -> findings         (B6 language prior)
  fact_prediction image + condition query -> YES/NO/UNCERTAIN   (9.2 generative)
  verification    image + candidate fact -> SUPPORTED/CONTRADICTED/INSUFFICIENT

Every instance keeps its study_id so cluster bootstrap and leakage checks can
group by study. Instances never contain the target report as model input.
"""
from .. import constants as C

CONDITION_QUERY = (
    "Look at the chest X-ray. Answer with exactly one word. "
    "Is there {subject}? Answer YES, NO, or UNCERTAIN."
)
SUBJECTS = {
    "enlarged_cardiomediastinum": "an enlarged cardiomediastinum",
    "cardiomegaly": "cardiomegaly",
    "lung_opacity": "a lung opacity",
    "lung_lesion": "a lung lesion",
    "edema": "pulmonary edema",
    "consolidation": "a consolidation",
    "pneumonia": "pneumonia",
    "atelectasis": "an atelectasis",
    "pneumothorax": "a pneumothorax",
    "pleural_effusion": "a pleural effusion",
    "pleural_other": "another pleural abnormality",
    "fracture": "a fracture",
    "support_devices": "a support device",
    "no_finding": "no acute abnormality",
}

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
FACT_WORD = {C.POLARITY_PRESENT: "YES", C.POLARITY_ABSENT: "NO",
             C.POLARITY_UNCERTAIN: "UNCERTAIN"}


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
                v = e.labels.get(cond)
                if v is None:
                    target_word, label_state = "UNCERTAIN", "blank"
                elif v == C.LABEL_POSITIVE:
                    target_word, label_state = "YES", "positive"
                else:
                    target_word, label_state = "NO", "negative"
                out.append({**base, "task": task, "condition": cond,
                            "question": CONDITION_QUERY.format(subject=SUBJECTS[cond]),
                            "target": target_word, "label_state": label_state,
                            "label_value": v})
        elif task == "verification":
            if facts_by_study is None:
                raise ValueError("verification needs facts_by_study")
            from .negative_sampler import sample_negatives
            facts = facts_by_study.get(e.study_id, [])
            for cand in sample_negatives(facts, None):
                claim = f"The X-ray shows {SUBJECTS.get(cand['entity'], cand['entity'])}"
                if cand.get("laterality") == "left":
                    claim = f"The X-ray shows {cand['entity']} on the left"
                elif cand.get("laterality") == "right":
                    claim = f"The X-ray shows {cand['entity']} on the right"
                out.append({**base, "task": task,
                            "negative_type": cand["negative_type"],
                            "claim": claim + ". Is this claim SUPPORTED, "
                            "CONTRADICTED, or INSUFFICIENT based on the image?",
                            "target": VERDICT_WORD[cand["verdict"]],
                            "verdict": cand["verdict"],
                            "text_only_detectable": cand["text_only_detectable"]})
        else:
            raise ValueError(f"unknown task '{task}'")
    return out


def group_by_study(instances):
    g = {}
    for inst in instances:
        g.setdefault(inst["study_id"], []).append(inst)
    return g
