"""Independent image-level labels for evaluation (task H, level 3).

The reference reports are what the model is trained on, so agreement with them
cannot show image-level factuality. This module is the INTERFACE for labels
that were produced independently of the report (radiologist-adjudicated
image-level labels, confirmed explicit negatives, evaluation-only annotations).
On this host no such annotation exists for MIMIC-CXR or IU X-ray (paths.yaml
declares none), so true image-level hallucination reduction is UNVERIFIED; the
interface is here so that an approved local file can be used the day it exists.

Rules
  * an annotation applies to a study only when its views match the views of
    the images actually supplied (`view_compatible`); otherwise it is skipped
    and counted;
  * labels are present / absent / uncertain / unknown; unknown never scores;
  * these labels are never used for training (`assert_evaluation_only`).
"""

from .. import constants as C

REQUIRED_FIELDS = ("study_id", "dataset", "source", "labels")
LABEL_VALUES = ("present", "absent", "uncertain", "unknown")


class IndependentAnnotation:
    def __init__(self, study_id, dataset, source, labels, views=None, split=None,
                 provenance=None):
        missing = [name for name, value in (("study_id", study_id), ("dataset", dataset),
                                            ("source", source), ("labels", labels)) if not value]
        if missing:
            raise ValueError(f"annotation is missing {missing}")
        bad = {k: v for k, v in labels.items() if k not in C.CONDITIONS or v not in LABEL_VALUES}
        if bad:
            raise ValueError(f"annotation has unknown observations or label values: {bad}")
        self.study_id, self.dataset, self.source, self.labels = study_id, dataset, source, labels
        self.views = list(views) if views else None       # None = not view specific
        self.split = split
        self.provenance = dict(provenance or {})


def load_independent_labels(path):
    """JSON (list or {"annotations": [...]}) or JSONL -> {study_id: IndependentAnnotation}."""
    import json
    import os
    rows = []
    with open(path) as f:
        text = f.read()
    if path.endswith(".jsonl") or not text.lstrip().startswith("["):
        try:
            doc = json.loads(text)
            rows = doc["annotations"] if isinstance(doc, dict) else doc
        except json.JSONDecodeError:
            rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        rows = json.loads(text)
    out = {}
    for r in rows:
        ann = IndependentAnnotation(**{k: v for k, v in r.items()
                                       if k in ("study_id", "dataset", "source", "labels", "views",
                                                "split", "provenance")})
        out[ann.study_id] = ann
    return out


def view_compatible(entry, annotation):
    """The annotation's views must equal the supplied images' views (order-free)."""
    if annotation.views is None:
        return True
    return sorted(annotation.views) == sorted(v for v in entry.views if v != "UNKNOWN")


def evaluate_statements(statements, annotation):
    """statements: {observation: 'present' | 'absent'} read from a generated report.
    -> {"correct", "wrong", "unverifiable"} observation lists against the
    independent labels (unknown and unannotated observations are unverifiable)."""
    correct, wrong, unverifiable = [], [], []
    for obs, stated in statements.items():
        truth = annotation.labels.get(obs, "unknown")
        if truth not in ("present", "absent"):
            unverifiable.append(obs)
        elif stated == truth:
            correct.append(obs)
        else:
            wrong.append(obs)
    return {"correct": correct, "wrong": wrong, "unverifiable": unverifiable}


def evaluate_reports(parsed_reports, entries, annotations):
    """parsed_reports: [{study_id, statements}] -> summary with view skips counted."""
    by_study = {e.study_id: e for e in entries}
    correct = wrong = unverifiable = skipped_views = missing = 0
    for rec in parsed_reports:
        ann = annotations.get(rec["study_id"])
        if ann is None:
            missing += 1
            continue
        if not view_compatible(by_study[rec["study_id"]], ann):
            skipped_views += 1
            continue
        r = evaluate_statements(rec["statements"], ann)
        correct, wrong, unverifiable = (correct + len(r["correct"]), wrong + len(r["wrong"]),
                                        unverifiable + len(r["unverifiable"]))
    return {"n_reports": len(parsed_reports), "n_correct": correct, "n_wrong": wrong,
            "n_unverifiable": unverifiable, "n_skipped_view_mismatch": skipped_views,
            "n_without_annotation": missing,
            "statement_accuracy": (round(correct / (correct + wrong), 4) if correct + wrong
                                   else None),
            "source": "independent image-level labels (not the reference report)"}


def assert_evaluation_only(purpose):
    if purpose != "evaluation":
        raise ValueError(f"independent image-level labels are evaluation-only (got {purpose!r})")


def availability(dataset, cfg):
    """Is an approved independent annotation declared for `dataset`? (paths.yaml
    key `independent_labels_<dataset>`.) UNAVAILABLE means image-level
    hallucination reduction is unverified — stated, never worked around."""
    path = cfg.get("resolved_paths", {}).get(f"independent_labels_{dataset}")
    import os
    if not path or not os.path.exists(path):
        return {"dataset": dataset, "status": "UNAVAILABLE",
                "note": "no independent image-level annotation is declared in configs/paths.yaml; "
                        "true image-level hallucination reduction remains UNVERIFIED"}
    return {"dataset": dataset, "status": "AVAILABLE", "path": path}


__all__ = ["IndependentAnnotation", "load_independent_labels", "view_compatible",
           "evaluate_statements", "evaluate_reports", "assert_evaluation_only", "availability"]
