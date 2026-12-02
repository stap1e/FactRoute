"""Manifest IO + split audit + dataset statistics (spec §5.2 outputs).

write_manifests():  data/processed/<dataset>/{train,val,test}.jsonl
                    + split_audit.json + dataset_statistics.json
The source annotation already carries the split; we never re-split.
audit_splits() asserts patient-level disjointness and flags multi-view studies.

Label sources (task A): `labels` keeps the source values (0.0 = negated OR not
mentioned). Where an explicit-negative source is available (MIMIC-CXR official
CheXpert table, see data.label_sources) the loader also fills
`explicit_labels`, and data.label_semantics.resolve_label turns both into a
clinical polarity. A stored 0.0 alone is never a clinical negative.
"""
import hashlib
import json
import os
from collections import Counter, defaultdict

from .. import constants as C
from . import label_semantics as LS
from .schemas import ManifestEntry

LABEL_KEY_MAP = {
    "No Finding": "no_finding",
    "Enlarged Cardiomediastinum": "enlarged_cardiomediastinum",
    "Cardiomegaly": "cardiomegaly",
    "Lung Lesion": "lung_lesion",
    "Lung Opacity": "lung_opacity",
    "Edema": "edema",
    "Consolidation": "consolidation",
    "Pneumonia": "pneumonia",
    "Atelectasis": "atelectasis",
    "Pneumothorax": "pneumothorax",
    "Pleural Effusion": "pleural_effusion",
    "Pleural Other": "pleural_other",
    "Fracture": "fracture",
    "Support Devices": "support_devices",
}


def normalize_label(v):
    """Source label -> one of {1.0, 0.0, -1.0, None}.

    -1.0 (uncertain) is kept as its own value: v1 passed it through and every
    consumer then fell into an `else: negative` branch (review CR-03).
    """
    state = C.label_state(v)                 # raises on unexpected values
    if state is None:
        return None
    return float(v)


def load_chen_annotation(annotation_path, image_root, dataset_name, explicit_labels=None,
                         label_source=None):
    """Chen-format annotation.json -> list[ManifestEntry].

    Labels are stored as {1.0, 0.0, -1.0, None}; 0.0 is negated-or-unlabelled
    (see factroute.constants).

    explicit_labels: {(subject_id, study_id): {cond: 1.0 | 0.0 | -1.0 | None}} from an
        explicit-negative-capable source (data.label_sources). A study without a
        row there gets explicit_labels={} — its stored 0.0 stays unresolved.
    label_source: provenance of that source, recorded per entry in
        metadata["explicit_label_source"].
    """
    with open(annotation_path) as f:
        raw = json.load(f)
    entries = []
    for split, rows in raw.items():
        for r in rows:
            labels = {dst: normalize_label(r.get(src))
                      for src, dst in LABEL_KEY_MAP.items()}
            patient = str(r.get("subject_id", r["id"].split("_")[0]))
            src_study = r.get("study_id")
            ex = explicit_labels.get((patient, str(src_study))) if explicit_labels else None
            entries.append(ManifestEntry(
                dataset=dataset_name,
                patient_id=patient,
                study_id=str(r["id"]),
                split=split,
                image_paths=[os.path.join(image_root, p) for p in r["image_path"]],
                views=[r.get("ViewPosition") or "UNKNOWN"] * len(r["image_path"]),
                report={"findings": (r.get("report") or "").strip(), "impression": ""},
                labels=labels,
                explicit_labels=dict(ex) if ex is not None else {},
                metadata={"source": "chen_annotation", "source_study_id": src_study,
                          "explicit_label_source": label_source},
            ))
    return entries


def write_manifests(entries, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    by_split = defaultdict(list)
    for e in entries:
        by_split[e.split].append(e)
    paths = {}
    for split, items in by_split.items():
        p = os.path.join(out_dir, f"{split}.jsonl")
        with open(p, "w") as f:
            for e in items:
                f.write(json.dumps(e.to_dict(), ensure_ascii=False) + "\n")
        paths[split] = p
    audit = audit_splits(entries)
    stats = dataset_statistics(entries)
    with open(os.path.join(out_dir, "split_audit.json"), "w") as f:
        json.dump(audit, f, indent=1)
    with open(os.path.join(out_dir, "dataset_statistics.json"), "w") as f:
        json.dump(stats, f, indent=1)
    with open(os.path.join(out_dir, "manifest.sha1"), "w") as f:
        h = hashlib.sha1()
        for split in sorted(paths):
            with open(paths[split], "rb") as part:
                h.update(part.read())
        f.write(h.hexdigest() + "\n")
    return paths, audit, stats


def load_manifest(out_dir, split):
    p = os.path.join(out_dir, f"{split}.jsonl")
    with open(p) as f:
        return [ManifestEntry.from_dict(json.loads(line)) for line in f if line.strip()]


def audit_splits(entries):
    """Patient-level disjointness + study integrity (spec §5.2 requirements)."""
    pat = {s: {e.patient_id for e in entries if e.split == s} for s in ("train", "val", "test")}
    stu = {s: {e.study_id for e in entries if e.split == s} for s in ("train", "val", "test")}
    pairs = [("train", "val"), ("train", "test"), ("val", "test")]
    overlap = {f"{a}_{b}": {"patients": len(pat[a] & pat[b]), "studies": len(stu[a] & stu[b])}
               for a, b in pairs}
    problems = []
    for a, b in pairs:
        if pat[a] & pat[b]:
            problems.append(f"patient overlap {a}-{b}: {len(pat[a] & pat[b])}")
    multi = sum(1 for e in entries if len(e.image_paths) > 1)
    return {
        "patient_disjoint": not problems,
        "problems": problems,
        "split_overlap": overlap,
        "n_studies": {s: len(stu[s]) for s in stu},
        "n_patients": {s: len(pat[s]) for s in pat},
        "n_multi_image_studies": multi,
        "n_images_total": sum(len(e.image_paths) for e in entries),
    }


def dataset_statistics(entries):
    """Per-split counts, label-provenance counts, report length, missing flags.

    label_distribution counts every cell by the RULE that fixed its polarity
    (data.label_semantics: explicit_positive, explicit_negative, uncertain_mention,
    masked_no_explicit_polarity, masked_merged_zero, masked_no_label,
    masked_source_conflict), so a cell without a stated polarity is never
    reported as a negative.
    """
    stats = {}
    for split in ("train", "val", "test"):
        items = [e for e in entries if e.split == split]
        lab = Counter()
        pos = Counter()
        empty_findings = 0
        missing_images = 0
        rep_len = []
        for e in items:
            if not e.report["findings"]:
                empty_findings += 1
            rep_len.append(len(e.report["findings"].split()))
            for l in LS.labelled_cells(e):
                lab[f"{l.entity}:{l.reason}"] += 1
                if l.polarity == LS.POSITIVE:
                    pos[l.entity] += 1
            if not e.image_paths:
                missing_images += 1
        stats[split] = {
            "n_studies": len(items),
            "n_studies_with_explicit_source": sum(1 for e in items if e.explicit_labels),
            "empty_findings": empty_findings,
            "missing_images": missing_images,
            "mean_report_words": round(sum(rep_len) / max(len(rep_len), 1), 1),
            "positive_counts": dict(pos),
            "label_distribution": dict(lab),
        }
    return stats
