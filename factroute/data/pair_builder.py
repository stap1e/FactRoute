"""Pair builder: (entry, facts) -> task instances for the four task types.

  report_sft      image(s) -> findings text            (B1..B5 report loss)
  text_only       instruction only -> findings         (B6 language prior)
  fact_prediction image + condition query -> YES/NO/UNCERTAIN   (9.2 generative)
  verification    image + candidate fact -> SUPPORTED/CONTRADICTED/INSUFFICIENT

Every instance keeps its study_id so cluster bootstrap and leakage checks can
group by study. Instances never contain the target report as model input.

Label semantics (factroute.constants): 1.0 -> YES, 0.0 -> NO, -1.0 -> UNCERTAIN,
None -> no instance. An UNKNOWN label is never supervised as a verdict: v1 taught
every blank cell as "UNCERTAIN" (review MJ-13).
"""
from .. import constants as C
from .claim_text import SUBJECTS, render_claim
from .verification_candidates import build_verification_candidates

CONDITION_QUERY = (
    "Look at the chest X-ray. Answer with exactly one word. "
    "Is there {subject}? Answer YES, NO, or UNCERTAIN."
)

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
FACT_WORD_BY_LABEL_STATE = {"positive": "YES", "negative": "NO", "uncertain": "UNCERTAIN"}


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
                state = C.label_state(e.labels.get(cond))
                if state is None:
                    continue                # unknown label: no verdict to teach
                out.append({**base, "task": task, "condition": cond,
                            "question": CONDITION_QUERY.format(subject=SUBJECTS[cond]),
                            "target": FACT_WORD_BY_LABEL_STATE[state], "label_state": state,
                            "label_value": e.labels[cond]})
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
