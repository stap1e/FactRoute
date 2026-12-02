"""Fixed evaluation sheets for training-dynamics monitoring (Phase 3A).

A sheet is built ONCE per (studies, pool, conditions, seed) with the audited M0
condition builder (visual_dependency.build_conditions), serialised as JSON and
hashed. Every checkpoint is then scored against the SAME sheet: the same
studies, questions, reference answers, control images (file paths + pixel
fingerprints, re-verified when loaded) and context lines, so two checkpoint
runs differ only in the model weights. The sheet of the full validation split
serves both the endpoint evaluation (all studies) and the monitoring subset (a
study filter of the same sheet).

Records carry the schema of visual_dependency.evaluate, so the M0 aggregations
apply unchanged (visual_dependency.summarize / _pair_rows). Results are cached
per (sheet hash, study filter, checkpoint identity, preprocessing, scoring or
decoding parameters, library versions) through utils.result_cache; an entry
whose metadata does not match the requested key is never read.

What a sheet does NOT fix: the model's answer. Fact scores are agreement with
report-derived reference answers, not image truth.
"""
import hashlib
import json
import os
import time

import torch
from PIL import Image

from .. import constants as C
from ..constants import IGNORE_INDEX
from ..data import label_semantics as LS
from ..data import matched_pairs as MP
from ..data.pair_builder import REPORT_INSTRUCTION
from ..models import layer_features as LF
from ..models.verifier import FACT_OPTIONS
from ..utils import result_cache as RC
from . import visual_dependency as VD

SHEET_VERSION = "phase3a-sheet-v1"
MONITOR_CONDITIONS = (VD.CORRECT, VD.NO_IMAGE, VD.NEUTRAL_IMAGE, VD.RANDOM_IMAGE, VD.MATCHED_OPPOSITE)
RECORD_SCORE_KEYS = ("candidates", "n_tokens", "log_prob", "log_prob_per_token", "probabilities", "argmax")


def _ids_sha(study_ids):
    return hashlib.sha256("\n".join(sorted(study_ids)).encode()).hexdigest()


# ------------------------------------------------------------------- the sheet
def build_sheet(entries, pool, conditions=MONITOR_CONDITIONS, seed=2026, loader=VD.load_images):
    """Rows = study x condition, each with the questions asked under it."""
    conditions = tuple(conditions)
    unknown = set(conditions) - set(VD.CONDITIONS)
    if unknown:
        raise ValueError(f"unknown conditions {sorted(unknown)}; choose from {VD.CONDITIONS}")
    pool_pairs = []
    for obs in C.CONDITIONS:
        pool_pairs += MP.build_pairs(pool, obs, seed=seed)
    touching = MP.pairs_by_study(pool_pairs)
    rows = []
    for entry in entries:
        conds, _ = VD.build_conditions(entry, pool, touching.get(entry.study_id, {}), conditions,
                                       seed, loader)
        cells = {l.entity: l for l in LS.labelled_cells(entry)}
        for cond in conds:
            asked = [c for c in C.CONDITIONS
                     if cells[c].polarity != LS.UNKNOWN and c != cond["target"]]
            if cond["target"] is not None:
                asked = [cond["target"]] + asked
            if not asked:
                continue
            rows.append({
                "study_id": entry.study_id, "patient_id": entry.patient_id, "split": entry.split,
                "condition": cond["name"], "target": cond["target"], "context": cond["context"],
                "image_study_id": cond["image_study_id"], "image_patient_id": cond["image_patient_id"],
                "image_paths": list(cond["image_paths"]), "n_images": len(cond["images"]),
                "study_fingerprints": cond["study_fingerprints"],
                "image_fingerprints": cond["image_fingerprints"],
                "non_target_eligible": cond.get("non_target_eligible"),
                "study_role": cond.get("study_role"),
                "pair_id": (cond.get("pair") or {}).get("pair_id"),
                "questions": [{"observation": c, "question": VD.question_for(c),
                               "reference": LS.supervision_eligibility(cells[c])["fact_qa"],
                               "reference_polarity": cells[c].polarity} for c in asked]})
    rows.sort(key=lambda r: (r["study_id"], r["condition"], r["target"] or ""))
    ids = {e.study_id for e in entries}
    meta = {"dataset": entries[0].dataset if entries else None,
            "split": entries[0].split if entries else None,
            "seed": int(seed), "conditions": list(conditions),
            "n_studies": len(entries), "n_rows": len(rows),
            "n_questions": sum(len(r["questions"]) for r in rows),
            "study_ids_sha256": _ids_sha(ids),
            "pool": {"n_studies": len(pool), "study_ids_sha256": _ids_sha(e.study_id for e in pool)},
            "matched_pairs_touching": len({p["pair_id"] for p in pool_pairs
                                            if p["positive_study_id"] in ids or p["negative_study_id"] in ids}),
            "builder": "visual_dependency.build_conditions (audited M0 conditions)"}
    return {"schema": SHEET_VERSION, "meta": meta, "rows": rows}


def sheet_sha256(sheet):
    """SHA-256 over schema, meta and rows (no timestamp inside)."""
    return hashlib.sha256(RC.canonical(sheet).encode()).hexdigest()


def save_sheet(sheet, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    sha = sheet_sha256(sheet)
    with open(path, "w") as f:
        json.dump(sheet, f, sort_keys=True)
    with open(path + ".sha256", "w") as f:
        f.write(sha + "\n")
    return sha


def load_sheet(path, expected_sha256=None):
    sheet = json.load(open(path))
    sha = sheet_sha256(sheet)
    if sheet.get("schema") != SHEET_VERSION:
        raise ValueError(f"{path}: sheet schema {sheet.get('schema')!r} is not {SHEET_VERSION!r}")
    if expected_sha256 and expected_sha256 != sha:
        raise ValueError(f"{path}: sheet sha256 {sha} differs from the expected {expected_sha256}")
    side = path + ".sha256"
    if os.path.exists(side) and open(side).read().strip() != sha:
        raise ValueError(f"{path}: sheet sha256 {sha} differs from its sidecar")
    return sheet, sha


def filter_rows(sheet, study_ids=None):
    if study_ids is None:
        return list(sheet["rows"])
    want = set(study_ids)
    return [r for r in sheet["rows"] if r["study_id"] in want]


# -------------------------------------------------------------------- scoring
def load_row_images(row, verify=True):
    """The exact images of a sheet row (neutral frames are synthesised)."""
    if row["condition"] == VD.NEUTRAL_IMAGE:
        imgs = [VD.neutral_image() for _ in range(row["n_images"])]
    else:
        imgs = [Image.open(p).convert("RGB") for p in row["image_paths"]]
    if verify and [VD.fingerprint(i) for i in imgs] != row["image_fingerprints"]:
        raise RuntimeError(f"study {row['study_id']} condition {row['condition']}: the image files no "
                           "longer match the fingerprints fixed in the sheet")
    return imgs


@torch.no_grad()
def score_rows(backbone, rows, batch_size=12, log=None):
    """One record per (row, question): sequence log-likelihood of every candidate."""
    records, t0 = [], time.time()
    for i, row in enumerate(rows):
        res = backbone.score_questions([q["question"] for q in row["questions"]],
                                       load_row_images(row), candidates=FACT_OPTIONS,
                                       context=row["context"], batch_size=batch_size)
        for q, r in zip(row["questions"], res):
            records.append({
                "study_id": row["study_id"], "patient_id": row["patient_id"], "split": row["split"],
                "condition": row["condition"], "target": row["target"], "observation": q["observation"],
                "reference": q["reference"], "reference_polarity": q["reference_polarity"],
                "question": q["question"], "image_study_id": row["image_study_id"],
                "image_patient_id": row["image_patient_id"],
                "study_fingerprints": row["study_fingerprints"],
                "image_fingerprints": row["image_fingerprints"], "context": row["context"],
                "non_target_eligible": row["non_target_eligible"], "study_role": row["study_role"],
                "pair_id": row["pair_id"],
                **{k: r[k] for k in RECORD_SCORE_KEYS},
                "answer": r["candidates"][r["argmax"]]})
        if log and ((i + 1) % 50 == 0 or i + 1 == len(rows)):
            log(f"[score] {i + 1}/{len(rows)} rows, {(time.time() - t0) / (i + 1):.2f} s per row")
    return records


def as_result(records, n_studies):
    """Shape visual_dependency.summarize expects (no generations / losses here)."""
    return {"records": records, "pairs": VD._pair_rows(records), "generations": [],
            "report_losses": [], "n_studies": n_studies}


@torch.no_grad()
def teacher_forced_report_loss(backbone, collator, entry, image_paths):
    """(mean CE per supervised token, supervised tokens) of the reference findings
    under the study's own image(s) — the training objective, evaluated."""
    images = [Image.open(p).convert("RGB") for p in image_paths]
    inst = {"task": "report_sft", "study_id": entry.study_id, "instruction": REPORT_INSTRUCTION,
            "target_text": entry.report["findings"], "reference": entry.report["findings"],
            "images": images, "image_paths": ["x"] * len(images)}
    batch = {k: (v.to(backbone.device_name) if torch.is_tensor(v) else v)
             for k, v in collator([inst]).items()}
    out = backbone.forward_report(batch)
    n_tok = int((batch["labels"] != IGNORE_INDEX).sum())
    return float(out.loss), n_tok


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 5) if xs else None


def fact_calibration(records, condition=VD.CORRECT):
    """Confidence / calibration of the fact answers under one condition
    (eligible facts: reference YES or NO)."""
    from collections import Counter
    from factroute.models.probing import calibration
    sel = [r for r in records if r["condition"] == condition and r["reference"] in ("YES", "NO")]
    out = {"definition": "p(reference answer) and argmax correctness over eligible facts",
           "n": len(sel),
           "accuracy": _mean([int(r["answer"] == r["reference"]) for r in sel]),
           "mean_p_reference": _mean([r["probabilities"][r["candidates"].index(r["reference"])] for r in sel]),
           "mean_max_probability": _mean([max(r["probabilities"]) for r in sel]),
           "answer_rates": dict(Counter(r["answer"] for r in records if r["condition"] == condition)),
           "answer_rate_by_reference": {ref: dict(Counter(r["answer"] for r in sel if r["reference"] == ref))
                                        for ref in ("YES", "NO")}}
    y = [int(r["answer"] == r["reference"]) for r in sel]
    p = [r["probabilities"][r["candidates"].index(r["reference"])] for r in sel]
    conf = [max(r["probabilities"]) for r in sel]
    if 0 < sum(y) < len(y):
        out["calibration_of_p_reference"] = calibration(y, p)
        out["confidence_calibration"] = calibration(y, conf)      # P(correct | stated confidence)
        out["accuracy_at_confidence"] = {}
        for t in (0.5, 0.9, 0.99):
            kept = [ok for ok, c in zip(y, conf) if c >= t]
            out["accuracy_at_confidence"][str(t)] = {
                "coverage": round(len(kept) / len(y), 5), "n": len(kept),
                "accuracy": round(sum(kept) / len(kept), 5) if kept else None}
    else:
        out["calibration_of_p_reference"] = None
        out["undefined"] = ["calibration: single-class correctness"]
    return out


# ----------------------------------------------------------------------- cache
def checkpoint_identity(model_dir, adapter_path=None):
    return LF.checkpoint_identity(model_dir, adapter_path)


def preprocessing_config(processor):
    return LF.preprocessing_config(processor)


def component_key(component, sheet_sha, study_ids, checkpoint, prep, params, versions):
    """The COMPLETE key of one evaluated component."""
    return {"component": component, "sheet_sha256": sheet_sha, "studies_sha256": _ids_sha(study_ids),
            "checkpoint": checkpoint, "preprocessing": prep, "params": params, "versions": versions}


def library_versions():
    import numpy as np
    import peft
    import transformers
    return {"python": __import__("platform").python_version(), "torch": torch.__version__,
            "transformers": transformers.__version__, "peft": peft.__version__, "numpy": np.__version__}


__all__ = ["SHEET_VERSION", "MONITOR_CONDITIONS", "build_sheet", "sheet_sha256", "save_sheet",
           "load_sheet", "filter_rows", "load_row_images", "score_rows", "as_result",
           "teacher_forced_report_loss", "fact_calibration", "checkpoint_identity", "preprocessing_config",
           "component_key", "library_versions"]
