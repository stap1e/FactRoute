"""Matched positive–negative study pairs (M0 target sensitivity; task F ranking).

A pair (a, b) for observation k requires:
  * a supervision-eligible POSITIVE label for k in a and an EXPLICIT NEGATIVE
    for k in b (data.label_semantics) — a stored 0.0 alone is never a negative,
    so IU X-ray (no explicit-negative source) yields no pairs;
  * different patients;
  * ONE split (train / val / test are never mixed);
  * the same view signature when `require_view` (MIMIC: PA / AP); studies
    without view metadata pair only with each other;
  * the most similar NON-TARGET label profile among the unused candidates
    (`match="profile"`: Hamming distance over the other 13 resolved polarities,
    where "unknown" is a state of its own and is never read as "absent"), a
    uniformly random unused candidate (`match="random"`) or the matched pairs
    with their negatives re-assigned (`match="shuffled"`, the label-preserving
    pair-shuffling control);
  * never a near-duplicate image of the positive when thumbnails are given
    (`signatures`; 8 x 8 gray difference below a threshold);
  * a deterministic outcome for (entries, condition, seed, match).

Observationally matched studies are NOT single-variable causal counterfactuals:
the match is on report-derived labels, not on pixels.
"""
import numpy as np
from PIL import Image

from .. import constants as C
from . import label_semantics as LS

_POLARITY_CODE = {LS.POSITIVE: 1, LS.NEGATIVE: 0, LS.UNCERTAIN: 2, LS.UNKNOWN: -1}
_MATCHES = ("profile", "random", "shuffled")


def label_profile(entry):
    """14 codes in canonical order: 1 positive | 0 explicit negative | 2 uncertain
    | -1 unknown."""
    return tuple(_POLARITY_CODE[l.polarity] for l in LS.labelled_cells(entry))


def profile_distance(a, b, exclude=None):
    """Hamming distance over the resolved polarities (unknown counts as a state)."""
    idx = [i for i, c in enumerate(C.CONDITIONS) if c != exclude]
    return int(sum(a[i] != b[i] for i in idx))


def known_unchanged(a, b, exclude=None):
    """Observations other than `exclude` whose polarity is KNOWN and EQUAL in
    both profiles. Two unknowns never count as "unchanged"."""
    return [C.CONDITIONS[i] for i in range(len(C.CONDITIONS))
            if C.CONDITIONS[i] != exclude and a[i] == b[i]
            and a[i] != _POLARITY_CODE[LS.UNKNOWN]]


def eligible(entries, condition, polarity):
    """Entries whose `condition` cell is binary-eligible with `polarity`."""
    want = LS.BINARY_POSITIVE if polarity == LS.POSITIVE else LS.BINARY_NEGATIVE
    return [e for e in entries
            if LS.supervision_eligibility(LS.resolve_label(e, condition))["binary"] == want]


def _view_key(entry):
    views = tuple(entry.views)
    known = bool(views) and all(v not in (None, "", "UNKNOWN") for v in views)
    return views if known else None


def _pair_record(p, n, condition, split, match="profile"):
    """Pair record; `non_target_distance` is always the TRUE Hamming distance of
    the two label profiles (never a search placeholder)."""
    pp, nn = label_profile(p), label_profile(n)
    same = known_unchanged(pp, nn, exclude=condition)
    return {"pair_id": f"{condition}|{p.study_id}|{n.study_id}", "observation": condition,
            "positive_study_id": p.study_id, "negative_study_id": n.study_id,
            "positive_patient_id": p.patient_id, "negative_patient_id": n.patient_id,
            "split": split, "view": list(p.views),
            "same_view": _view_key(p) == _view_key(n),
            "non_target_distance": profile_distance(pp, nn, exclude=condition),
            "n_non_target_compared": len(C.CONDITIONS) - 1,
            "known_unchanged_non_targets": same, "n_known_unchanged": len(same),
            "match": match}


NEAR_DUPLICATE_THRESHOLD = 4.0          # mean gray-level difference over 8x8 thumbnails


def image_signature(img):
    """8 x 8 grayscale thumbnail: a cheap perceptual signature for near-duplicate
    detection (two exposures of the same frame differ by ~0, two chest X-rays of
    different patients do not)."""
    return np.asarray(img.convert("L").resize((8, 8), Image.BILINEAR), dtype=np.float32)


def near_duplicate(sig_a, sig_b, threshold=NEAR_DUPLICATE_THRESHOLD):
    return bool(np.abs(np.asarray(sig_a, dtype=np.float32) - np.asarray(sig_b, dtype=np.float32))
                .mean() < threshold)


def _shuffle_negatives(pairs, by_study, seed, require_view):
    """Label-preserving pair shuffling (control arm): the SAME matched negatives
    are re-assigned to other positives; a re-assignment that would pair one
    patient with itself (or break the view constraint) keeps its original partner."""
    if len(pairs) < 2:
        return pairs
    rng = np.random.default_rng(int(seed) + 1)
    negs = [pairs[i]["negative_study_id"] for i in rng.permutation(len(pairs))]
    out = []
    for p, nid in zip(pairs, negs):
        n = by_study[nid]
        if n.patient_id == p["positive_patient_id"] or (
                require_view and list(n.views) != p["view"]):
            nid = p["negative_study_id"]
            n = by_study[nid]
        pos = by_study[p["positive_study_id"]]
        out.append({**_pair_record(pos, n, p["observation"], p["split"], match="shuffled"),
                    "original_negative_study_id": p["negative_study_id"]})
    return out


def build_pairs(entries, condition, seed=2026, match="profile", max_pairs=None,
                require_view=True, signatures=None):
    """One-to-one (positive study, negative study) pairs for `condition`.

    match='profile'   each positive takes the unused negative with the closest
                      non-target label profile (the matched arm)
    match='random'    a uniformly random unused negative (random-pair control)
    match='shuffled'  the profile-matched pairs with their negatives re-assigned
                      (label-preserving pair-shuffling control)
    Each negative study is used at most once; positives are visited in a seeded
    order. `signatures` ({study_id: image_signature}) excludes negatives whose
    image is a near-duplicate of the positive's. Returns [] when either polarity
    has no eligible study.
    """
    if match not in _MATCHES:
        raise ValueError(f"unknown matching {match!r}; choose from {_MATCHES}")
    splits = {e.split for e in entries}
    if len(splits) > 1:
        raise ValueError("pairs are built within ONE split; pass the entries of a single split")
    if not entries:
        return []
    pos, neg = eligible(entries, condition, LS.POSITIVE), eligible(entries, condition, LS.NEGATIVE)
    if not pos or not neg:
        return []
    rng = np.random.default_rng(int(seed))
    # sorted first: the seeded permutation then acts on a canonical order, so the
    # pairs do not depend on the order the studies were passed in
    pos = sorted(pos, key=lambda e: e.study_id)
    neg = sorted(neg, key=lambda e: e.study_id)
    pos = [pos[i] for i in rng.permutation(len(pos))]
    neg = [neg[i] for i in rng.permutation(len(neg))]
    k = C.CONDITIONS.index(condition)
    mask = np.array([i != k for i in range(len(C.CONDITIONS))])
    neg_prof = np.array([label_profile(e) for e in neg], dtype=np.int8)
    view_ids = {}
    neg_view = np.array([view_ids.setdefault(_view_key(n), len(view_ids)) for n in neg])
    pat_ids = {}
    neg_pat = np.array([pat_ids.setdefault(n.patient_id, len(pat_ids)) for n in neg])
    sig = {e.study_id: signatures[e.study_id] for e in neg + pos if e.study_id in (signatures or {})}
    used = np.zeros(len(neg), dtype=bool)
    pairs = []
    for p in pos:
        pp = np.array(label_profile(p), dtype=np.int8)
        dist = ((neg_prof[:, mask] != pp[mask]).sum(axis=1) if match in ("profile", "shuffled")
                else np.zeros(len(neg), dtype=np.int32))
        ok = ~used
        ok &= neg_pat != pat_ids.get(p.patient_id, -1)          # never the same patient
        if require_view:
            ok &= neg_view == view_ids.get(_view_key(p), -1)
        if signatures and p.study_id in sig:
            for j, n in enumerate(neg):                   # near-duplicates are never paired
                if n.study_id in sig and near_duplicate(sig[p.study_id], sig[n.study_id]):
                    ok[j] = False
        if not ok.any():
            continue
        cand = np.flatnonzero(ok)
        j = int(cand[np.argmin(dist[cand])])                # ties -> first in seeded order
        used[j] = True
        pairs.append(_pair_record(p, neg[j], condition, entries[0].split,
                                  match="profile" if match == "shuffled" else match))
        if max_pairs and len(pairs) >= int(max_pairs):
            break
    if match == "shuffled":
        pairs = _shuffle_negatives(pairs, {e.study_id: e for e in entries}, seed, require_view)
    return pairs


def pairs_by_study(pairs):
    """{study_id: {observation: pair}} — every pair is reachable from both sides."""
    out = {}
    for p in pairs:
        for side in ("positive_study_id", "negative_study_id"):
            out.setdefault(p[side], {})[p["observation"]] = p
    return out


def validate_pairs(pairs, by_study):
    """Raise on an invalid pair: same patient, mixed splits, or a side whose
    label is not eligible for its role. `by_study`: {study_id: ManifestEntry}."""
    for p in pairs:
        a, b = by_study[p["positive_study_id"]], by_study[p["negative_study_id"]]
        if a.patient_id == b.patient_id:
            raise ValueError(f"pair {p['pair_id']}: both studies belong to one patient")
        if a.split != b.split or p["split"] != a.split:
            raise ValueError(f"pair {p['pair_id']}: studies come from different splits")
        for entry, want in ((a, LS.BINARY_POSITIVE), (b, LS.BINARY_NEGATIVE)):
            got = LS.supervision_eligibility(LS.resolve_label(entry, p["observation"]))["binary"]
            if got != want:
                raise ValueError(f"pair {p['pair_id']}: {entry.study_id} is {got!r} for "
                                 f"{p['observation']}, expected {want!r}")
    return True


def pair_quality(pairs):
    """Matching-quality diagnostics over a list of pairs."""
    if not pairs:
        return {"n_pairs": 0, "note": "no pair could be built (no explicit negatives, or "
                                      "no candidate with the required view)"}
    dist = [p["non_target_distance"] for p in pairs]
    known = [p["n_known_unchanged"] for p in pairs]
    return {"n_pairs": len(pairs),
            "same_view_fraction": round(sum(p["same_view"] for p in pairs) / len(pairs), 4),
            "non_target_distance": {"mean": round(float(np.mean(dist)), 4),
                                    "median": float(np.median(dist)), "min": int(min(dist)),
                                    "max": int(max(dist))},
            "known_unchanged_non_targets": {"mean": round(float(np.mean(known)), 4),
                                            "max": int(max(known))},
            "n_positives_unpaired": None,
            "note": "observational match on report-derived labels; not a causal counterfactual"}


__all__ = ["NEAR_DUPLICATE_THRESHOLD", "label_profile", "profile_distance", "known_unchanged",
           "eligible", "image_signature", "near_duplicate", "build_pairs", "pairs_by_study",
           "validate_pairs", "pair_quality"]
