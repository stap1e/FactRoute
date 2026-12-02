"""Deterministic patient-aware subsets: whole patients only, exact target,
hash-verified manifest files, and an audit that never touches model output."""
import json

import pytest

from conftest import make_entry
from factroute.data import subsets as SB


def _counts(seed=1, n_patients=60):
    rng = __import__("random").Random(seed)
    return {f"p{i:03d}": [f"s{i:03d}_{j}" for j in range(rng.choice([1, 1, 1, 2, 2, 3, 5]))]
            for i in range(n_patients)}


def test_select_is_whole_patient_exact_and_seed_ordered():
    counts = _counts()
    sel = SB.select(counts, 50, seed=2026)
    assert len(sel["studies"]) == 50
    assert sorted(sel["studies"]) == sorted(s for p in sel["patients"] for s in counts[p])
    # a patient is never split: every selected patient contributes all its studies
    assert all(s in sel["studies"] for p in sel["patients"] for s in counts[p])
    # the greedy prefix follows the seeded key order; the filler comes from the rest
    order = sorted(counts, key=lambda p: SB.patient_key(2026, p))
    assert sel["patients"][:len(sel["patients"]) - len(sel["filler_patients"])] == order[:len(sel["patients"]) - len(sel["filler_patients"])]
    # deterministic and independent of the mapping's insertion order
    flipped = dict(reversed(list(counts.items())))
    assert SB.select(flipped, 50, seed=2026)["studies"] == sel["studies"]
    assert SB.select(counts, 50, seed=7)["studies"] != sel["studies"]


def test_select_refuses_impossible_targets():
    counts = _counts()
    total = sum(len(v) for v in counts.values())
    with pytest.raises(ValueError, match="exceeds"):
        SB.select(counts, total + 1)
    with pytest.raises(ValueError):
        SB.select(counts, 0)


def test_select_entries_reports_who_is_not_eligible(tmp_path):
    img = tmp_path / "a.jpg"
    img.write_bytes(b"x")
    entries = [make_entry(patient="p1", study="s1", image_paths=[str(img)]),
               make_entry(patient="p1", study="s2", image_paths=[str(img)]),
               make_entry(patient="p2", study="s3", image_paths=[str(tmp_path / "missing.jpg")]),
               make_entry(patient="p3", study="s4", image_paths=[str(img)],
                          report={"findings": "   ", "impression": ""})]
    sel = SB.select_entries(entries, 2, seed=2026)
    assert sel["not_eligible"] == {"missing_image": 1, "empty_findings": 1}
    assert sorted(sel["studies"]) == ["s1", "s2"] and sel["patients"] == ["p1"]
    assert sel["n_eligible_studies"] == 2 and sel["n_eligible_patients"] == 1


def test_manifest_round_trip_verifies_the_hash(tmp_path):
    rows = [{"rank": 0, "study_id": "s1", "patient_id": "p1", "split": "train", "n_images": 1,
             "views": ["PA"], "findings_words": 9}]
    path = str(tmp_path / "m.jsonl")
    sha = SB.write_manifest(path, rows, {"name": "x", "algorithm": {"seed": 2026}})
    got, got_sha = SB.read_manifest(path)
    assert got == rows and got_sha == sha and len(sha) == 64
    assert SB.read_manifest(path, expected_sha256=sha)[0] == rows
    with pytest.raises(ValueError, match="expected"):
        SB.read_manifest(path, expected_sha256="0" * 64)
    with open(path, "a") as f:                                   # tampered after the fact
        f.write("\n")
    with pytest.raises(ValueError, match="sidecar"):
        SB.read_manifest(path)


def test_audit_and_comparison_detect_a_shifted_subset():
    full = []
    for i in range(40):
        labels = {"no_finding": 1.0} if i % 2 else {"edema": 1.0, "no_finding": 0.0}
        full.append(make_entry(patient=f"p{i % 20:02d}", study=f"s{i:02d}", labels=labels,
                               views=["PA"] if i % 4 else ["AP"],
                               report={"findings": " ".join(["word"] * (20 + i)), "impression": ""}))
    stats = SB.audit_stats(full)
    assert stats["n_studies"] == 40 and stats["n_patients"] == 20
    assert stats["labels"]["edema"][SB.LS.POSITIVE] == 20 and stats["labels"]["no_finding"][SB.LS.POSITIVE] == 20
    assert stats["views_studies"] == {"AP": 10, "PA": 30} and stats["view_share"]["PA"] == 0.75
    assert stats["eligibility"]["studies_with_eligible_cell"] == 40
    # shifted subset: only the AP patients -> the full PA share must fall outside its interval
    sub = [e for e in full if e.views == ["AP"]]
    cmp = SB.compare_populations(full, sub, n_boot=100, seed=2026)
    assert cmp["per_statistic"]["pa_share"]["full_inside_subset_ci95"] is False
    # a random subset of most patients: the full value lies inside the interval
    sub2 = [e for e in full if int(e.patient_id[1:]) < 16]
    cmp2 = SB.compare_populations(full, sub2, n_boot=100, seed=2026)
    assert cmp2["per_statistic"]["pa_share"]["full_inside_subset_ci95"] is True
    assert cmp2["conditional_positive_cooccurrence_top_deviations"]
    boot = SB.cluster_bootstrap(sub2, n_boot=50)
    lo, hi = boot["pa_share"]["ci95"]
    assert lo <= boot["pa_share"]["value"] <= hi


def test_select_entries_never_splits_a_patient_even_through_the_filler():
    counts = {f"p{i}": [f"s{i}_{j}" for j in range(1 + i % 7)] for i in range(200)}
    for target in (1, 2, 9, 333, 700):
        sel = SB.select(counts, target, seed=2026)
        assert len(sel["studies"]) == target
        assert set(sel["studies"]) == {s for p in sel["patients"] for s in counts[p]}
        assert not (set(sel["filler_patients"]) & set(sel["patients"][:len(sel["patients"]) - len(sel["filler_patients"])]))


def test_cluster_bootstrap_reports_studies_per_patient_the_right_way_round():
    # every patient has exactly two studies: the ratio must be 2, never 1/2
    entries = [make_entry(patient=f"p{i:02d}", study=f"s{i:02d}{k}", labels={"no_finding": 1.0})
               for i in range(30) for k in range(2)]
    boot = SB.cluster_bootstrap(entries, n_boot=20, seed=2026)
    assert boot["studies_per_patient"]["value"] == 2.0 and boot["studies_per_patient"]["ci95"] == [2.0, 2.0]
    assert boot["positive_share::no_finding"]["value"] == 1.0
    full = entries + [make_entry(patient="px", study=f"sx{k}", labels={"no_finding": 1.0}) for k in range(6)]
    cmp = SB.compare_populations(full, entries[:40], n_boot=20, seed=2026)
    # 2 studies/patient vs 66/31 in the population: that value lies outside [2, 2]
    assert cmp["per_statistic"]["studies_per_patient"]["full"] == round(66 / 31, 3) == 2.129
    assert cmp["per_statistic"]["studies_per_patient"]["full_inside_subset_ci95"] is False


def test_refresh_meta_never_touches_the_manifest_body(tmp_path):
    path = str(tmp_path / "m.jsonl")
    rows = [{"rank": 0, "study_id": "s1", "patient_id": "p1", "split": "train", "n_images": 1,
             "views": ["PA"], "findings_words": 3}]
    sha = SB.write_manifest(path, rows, {"name": "x"})
    before = open(path, "rb").read()
    assert SB.refresh_meta(path, sha, {"name": "x", "mode": "refresh"}) == sha
    assert open(path, "rb").read() == before
    assert json.load(open(path + ".meta.json"))["mode"] == "refresh"
    with pytest.raises(ValueError, match="does not hash"):
        SB.refresh_meta(path, "0" * 64, {"name": "x"})
