"""Deterministic, patient-aware study subsets (Phase 3A).

Selection unit is the PATIENT: a patient's eligible studies are all in the
subset or all out. No patient is split between a subset and its complement, so
the complement of a training subset stays usable as patient-disjoint extra
data (for example calibration rows for probes) without touching the subset's
patients, and a subset never inherits the patient concentration of manifest
order (the first 40 MIMIC studies of each split come from 1-2 patients).

Order: patients sorted by sha256("<seed>:<patient_id>") ascending — a pure
function of the seed, independent of Python's hash randomisation and of the
manifest order. Patients are taken in that order while they still fit the
target number of studies; the residual is filled with whole patients from the
REST of the order (the first that fits, repeated), so the subset holds exactly
the target whenever the split has enough eligible studies.

No model output and no validation or test statistic enters the selection.
A subset file is a JSONL manifest plus a sidecar meta JSON that carries the
SHA-256 of the manifest file, the parent manifest, the algorithm and the code
state; readers verify the hash before using the subset.
"""
import datetime
import hashlib
import json
import os
from collections import Counter

import numpy as np

from .. import constants as C
from . import label_semantics as LS

MANIFEST_FIELDS = ("rank", "study_id", "patient_id", "split", "n_images", "views", "findings_words")
STATES = (LS.POSITIVE, LS.NEGATIVE, LS.UNCERTAIN, LS.UNKNOWN)


# ------------------------------------------------------------------ eligibility
def eligibility(entry, image_exists=None):
    """(eligible, reason). Report SFT needs a findings text and existing images."""
    words = len((entry.report.get("findings") or "").split())
    if words < 1:
        return False, "empty_findings"
    image_exists = image_exists or os.path.exists
    if not all(image_exists(p) for p in entry.image_paths):
        return False, "missing_image"
    return True, "ok"


# -------------------------------------------------------------------- selection
def patient_key(seed, patient_id):
    return hashlib.sha256(f"{int(seed)}:{patient_id}".encode()).hexdigest()


def _fill_residual(rest, studies_by_patient, residual):
    """Whole patients of `rest` whose study counts sum to EXACTLY `residual`
    (fewest patients; among equally few, the earliest in order). Classic
    subset-sum reachability over sums 0..residual; None per unreachable sum."""
    if residual == 0:
        return []
    reach = {0: []}
    for q in rest:                                  # order is the seeded order
        c = len(studies_by_patient[q])
        for s in sorted(reach, reverse=True):
            if s + c > residual or (s + c in reach and len(reach[s + c]) <= len(reach[s]) + 1):
                continue
            cand = reach[s] + [q]
            reach[s + c] = cand
        if residual in reach and len(reach[residual]) == 1:
            break                                   # a single exact patient: nothing fewer exists
    if residual not in reach:
        raise ValueError(f"cannot fill a residual of {residual} studies with whole patients")
    return reach[residual]


def select(studies_by_patient, target, seed=2026):
    """Whole-patient subset of exactly `target` studies.

    studies_by_patient: {patient_id: [study_id, ...]} — ELIGIBLE studies only.
    Returns the selected patients, the filler patients, the study ids (patient
    order, then study id) and a description of what the algorithm did.
    """
    target = int(target)
    total = sum(len(v) for v in studies_by_patient.values())
    if target < 1:
        raise ValueError("target must be >= 1")
    if target > total:
        raise ValueError(f"target {target} exceeds the {total} eligible studies")
    order = sorted(studies_by_patient, key=lambda p: patient_key(seed, p))
    chosen, n, i = [], 0, 0
    while i < len(order) and n + len(studies_by_patient[order[i]]) <= target:
        chosen.append(order[i])
        n += len(studies_by_patient[order[i]])
        i += 1
    filler = _fill_residual(order[i:], studies_by_patient, target - n)
    patients = chosen + filler
    studies = [(p, s) for p in patients for s in sorted(studies_by_patient[p])]
    return {"patients": patients, "filler_patients": filler, "studies": [s for _, s in studies],
            "patient_of": {s: p for p, s in studies},
            "algorithm": {
                "unit": "patient (all eligible studies of a selected patient are included)",
                "order": f"sha256('{seed}:<patient_id>') ascending",
                "greedy": f"{len(chosen)} patients taken in order up to {n} studies",
                "filler": (f"{len(filler)} whole patient(s) from the rest of the order for the "
                           f"residual {target - n} (fewest patients; earliest in order among equals)"
                           if filler else "none"),
                "seed": int(seed), "target": target}}


def select_entries(entries, target, seed=2026, eligible=None):
    """`select` over manifest entries; returns the selection + the audit of who
    was not eligible."""
    eligible = eligible or eligibility
    keep, dropped = [], Counter()
    for e in entries:
        ok, reason = eligible(e)
        if ok:
            keep.append(e)
        else:
            dropped[reason] += 1
    by_patient = {}
    for e in keep:
        by_patient.setdefault(e.patient_id, []).append(e.study_id)
    sel = select(by_patient, target, seed)
    sel["not_eligible"] = dict(dropped)
    sel["n_eligible_studies"] = len(keep)
    sel["n_eligible_patients"] = len(by_patient)
    return sel


# ------------------------------------------------------------- manifest files
def manifest_rows(entries, sel):
    rank = {s: i for i, s in enumerate(sel["studies"])}
    out = []
    for e in sorted(entries, key=lambda e: rank.get(e.study_id, 10 ** 9)):
        if e.study_id not in rank:
            continue
        out.append({"rank": rank[e.study_id], "study_id": e.study_id, "patient_id": e.patient_id,
                    "split": e.split, "n_images": len(e.image_paths), "views": list(e.views),
                    "findings_words": len((e.report.get("findings") or "").split())})
    return out


def _manifest_body(rows):
    return "".join(json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n" for r in rows)


def _write_meta(path, sha, meta, n_rows):
    full = {**meta, "manifest_file": os.path.basename(path), "manifest_sha256": sha,
            "n_rows": n_rows, "row_fields": list(MANIFEST_FIELDS),
            "created": datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")}
    with open(path + ".meta.json", "w") as f:
        json.dump(full, f, indent=1, sort_keys=True)


def write_manifest(path, rows, meta):
    """JSONL manifest (canonical rows) + `<path>.meta.json` with its SHA-256."""
    body = _manifest_body(rows)
    sha = hashlib.sha256(body.encode()).hexdigest()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        f.write(body)
    _write_meta(path, sha, meta, len(rows))
    return sha


def refresh_meta(path, sha, meta):
    """Rewrite ONLY the sidecar of an existing manifest whose body hashes to `sha`
    (the manifest bytes are read, never written)."""
    if hashlib.sha256(open(path, "rb").read()).hexdigest() != sha:
        raise ValueError(f"{path}: body does not hash to {sha}")
    n_rows = sum(1 for line in open(path) if line.strip())
    _write_meta(path, sha, meta, n_rows)
    return sha


def read_manifest(path, expected_sha256=None):
    """(rows, sha256). The hash is verified against `expected_sha256` and against
    the sidecar meta when one exists; a mismatch is an error, never a warning."""
    raw = open(path, "rb").read()
    sha = hashlib.sha256(raw).hexdigest()
    sidecar = path + ".meta.json"
    if os.path.exists(sidecar):
        want = json.load(open(sidecar)).get("manifest_sha256")
        if want and want != sha:
            raise ValueError(f"{path}: sha256 {sha} differs from its sidecar {want}")
    if expected_sha256 and expected_sha256 != sha:
        raise ValueError(f"{path}: sha256 {sha} differs from the expected {expected_sha256}")
    rows = [json.loads(line) for line in raw.decode().splitlines() if line.strip()]
    for r in rows:
        missing = [k for k in MANIFEST_FIELDS if k not in r]
        if missing:
            raise ValueError(f"{path}: row lacks {missing}")
    return rows, sha


# ------------------------------------------------------------------ statistics
def _quantiles(x):
    if len(x) == 0:
        return None
    q = np.percentile(x, [0, 5, 25, 50, 75, 95, 100])
    return {k: float(v) for k, v in zip(("min", "p5", "p25", "median", "p75", "p95", "max"), q)}


def audit_stats(entries):
    """Descriptive statistics of a study population (no model involved)."""
    obs = list(C.CONDITIONS)
    n = len(entries)
    pats = Counter(e.patient_id for e in entries)
    words = np.array([len((e.report["findings"] or "").split()) for e in entries], dtype=float)
    states = {o: Counter() for o in obs}
    reasons = {o: Counter() for o in obs}
    pos = {o: np.zeros(n, dtype=bool) for o in obs}
    neg = np.zeros(n, dtype=bool)
    elig_cells = np.zeros(n, dtype=int)
    for i, e in enumerate(entries):
        for lab in LS.labelled_cells(e):
            states[lab.entity][lab.polarity] += 1
            reasons[lab.entity][lab.reason] += 1
            pos[lab.entity][i] = lab.polarity == LS.POSITIVE
            neg[i] |= lab.polarity == LS.NEGATIVE
            elig_cells[i] += lab.polarity in (LS.POSITIVE, LS.NEGATIVE)
    co = {a: {b: int((pos[a] & pos[b]).sum()) for b in obs} for a in obs}
    studies_view = Counter(("mixed" if len(set(e.views)) > 1 else e.views[0]) if e.views else "none"
                           for e in entries)
    return {
        "n_studies": n, "n_patients": len(pats),
        "studies_per_patient": {"mean": round(n / max(len(pats), 1), 3), "max": max(pats.values()) if pats else 0,
                                "quantiles": _quantiles(list(pats.values()))},
        "patients_by_study_count": dict(sorted(Counter(pats.values()).items())),
        "findings_words": {"mean": float(words.mean()) if n else None, "quantiles": _quantiles(words)},
        "views_studies": dict(studies_view),
        "view_share": {v: round(k / n, 4) for v, k in studies_view.items()} if n else {},
        "labels": {o: {s: states[o][s] for s in STATES} for o in obs},
        "label_reasons": {o: dict(reasons[o]) for o in obs},
        "label_share": {o: {s: round(states[o][s] / n, 5) for s in STATES} for o in obs} if n else {},
        "eligibility": {"eligible_binary_cells": int(elig_cells.sum()),
                        "eligible_binary_cells_per_study": float(elig_cells.mean()) if n else None,
                        "studies_with_eligible_cell": int((elig_cells > 0).sum()),
                        "studies_with_explicit_negative": int(neg.sum())},
        "positive_cooccurrence_counts": co,
    }


def _patient_arrays(entries):
    """Per-patient additive sufficient statistics for the cluster bootstrap."""
    obs = list(C.CONDITIONS)
    idx = {}
    rows = []
    for e in entries:
        p = idx.setdefault(e.patient_id, len(idx))
        if p == len(rows):
            rows.append([0.0, 0.0, 0.0, 0.0] + [0.0] * (2 * len(obs)))   # studies, PA, words, eligible cells
        r = rows[p]
        r[0] += 1
        r[1] += (1 if e.views and e.views[0] == "PA" else 0)
        r[2] += len((e.report["findings"] or "").split())
        for j, lab in enumerate(LS.labelled_cells(e)):
            r[4 + 2 * j] += lab.polarity == LS.POSITIVE
            r[5 + 2 * j] += lab.polarity == LS.NEGATIVE
            r[3] += lab.polarity in (LS.POSITIVE, LS.NEGATIVE)
    return np.array(rows) if rows else np.zeros((0, 4 + 2 * len(obs)))


def cluster_bootstrap(entries, n_boot=200, seed=2026):
    """Patient-cluster bootstrap of the ratios a subset is compared on.

    Returns {statistic: {"value", "ci95": [lo, hi]}} — the CI of the statistic
    under resampling PATIENTS of the same population (a design with one
    observation per patient has the narrowest interval; multi-study patients
    widen it).
    """
    obs = list(C.CONDITIONS)
    A = _patient_arrays(entries)
    P = len(A)
    out = {}
    if P == 0:
        return out

    def ratios(a):
        n = a[0]
        res = {"studies_per_patient": n / P if n else np.nan,      # studies drawn / patients drawn
               "pa_share": a[1] / n if n else np.nan,
               "mean_findings_words": a[2] / n if n else np.nan,
               "eligible_binary_cells_per_study": a[3] / n if n else np.nan}
        for j, o in enumerate(obs):
            res[f"positive_share::{o}"] = a[4 + 2 * j] / n if n else np.nan
            res[f"explicit_negative_share::{o}"] = a[5 + 2 * j] / n if n else np.nan
        return res
    point = ratios(A.sum(0))
    rng = np.random.default_rng(int(seed))
    draws = []
    for _ in range(int(n_boot)):
        counts = np.bincount(rng.integers(0, P, P), minlength=P).astype(float)
        draws.append(ratios(counts @ A))
    for k, v in point.items():
        vals = np.array([d[k] for d in draws], dtype=float)
        vals = vals[np.isfinite(vals)]
        out[k] = {"value": round(float(v), 5) if np.isfinite(v) else None,
                  "ci95": [round(float(np.percentile(vals, 2.5)), 5), round(float(np.percentile(vals, 97.5)), 5)]
                  if len(vals) else None}
    return out


def compare_populations(full_entries, subset_entries, n_boot=200, seed=2026):
    """Full-split value vs subset value for every ratio, with the subset's
    patient-cluster bootstrap interval and whether the full value lies in it."""
    full, sub = audit_stats(full_entries), audit_stats(subset_entries)
    boot = cluster_bootstrap(subset_entries, n_boot=n_boot, seed=seed)
    obs = list(C.CONDITIONS)
    pairs = {"studies_per_patient": (full["studies_per_patient"]["mean"], "studies_per_patient"),
             "pa_share": (full["view_share"].get("PA", 0.0), "pa_share"),
             "mean_findings_words": (full["findings_words"]["mean"], "mean_findings_words"),
             "eligible_binary_cells_per_study": (full["eligibility"]["eligible_binary_cells_per_study"],
                                                 "eligible_binary_cells_per_study")}
    for o in obs:
        pairs[f"positive_share::{o}"] = (full["label_share"][o][LS.POSITIVE], f"positive_share::{o}")
        pairs[f"explicit_negative_share::{o}"] = (full["label_share"][o][LS.NEGATIVE], f"explicit_negative_share::{o}")
    rows = {}
    for name, (full_value, key) in pairs.items():
        b = boot.get(key, {})
        lo, hi = (b.get("ci95") or [None, None])
        sub_value = b.get("value")
        rows[name] = {"full": round(float(full_value), 5) if full_value is not None else None,
                      "subset": sub_value, "subset_ci95": [lo, hi],
                      "difference": (round(sub_value - full_value, 5)
                                     if sub_value is not None and full_value is not None else None),
                      "full_inside_subset_ci95": (bool(lo <= full_value <= hi)
                                                  if lo is not None and full_value is not None else None)}
    # conditional co-occurrence P(b positive | a positive): largest deviations
    dev = []
    cf, cs = full["positive_cooccurrence_counts"], sub["positive_cooccurrence_counts"]
    for a in obs:
        for b in obs:
            if cf[a][a] and cs[a][a]:
                dev.append({"given": a, "and": b, "full": round(cf[a][b] / cf[a][a], 4),
                            "subset": round(cs[a][b] / cs[a][a], 4),
                            "difference": round(cs[a][b] / cs[a][a] - cf[a][b] / cf[a][a], 4)})
    dev.sort(key=lambda d: -abs(d["difference"]))
    return {"per_statistic": rows,
            "max_abs_difference": max((abs(r["difference"]) for r in rows.values() if r["difference"] is not None),
                                      default=None),
            "n_statistics_outside_ci95": sum(r["full_inside_subset_ci95"] is False for r in rows.values()),
            "conditional_positive_cooccurrence_top_deviations": dev[:12],
            "conditional_positive_cooccurrence_n_pairs_diff_gt_0.05": sum(abs(d["difference"]) > 0.05 for d in dev),
            "bootstrap": {"unit": "patient", "n_boot": int(n_boot), "seed": int(seed),
                          "note": "interval of the SUBSET statistic under patient resampling; the full "
                                  "population is fixed, so 'full inside the interval' is a sampling-noise "
                                  "check, not a test"}}


__all__ = ["MANIFEST_FIELDS", "eligibility", "patient_key", "select", "select_entries", "manifest_rows",
           "write_manifest", "refresh_meta", "read_manifest", "audit_stats", "cluster_bootstrap", "compare_populations"]
