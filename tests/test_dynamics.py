"""Algebraic gain decomposition on fixed-sheet records: exact identity, paired
patient-clustered intervals, complete-fact population, matched-pair clusters."""
import numpy as np
import pytest

from factroute.analysis import dynamics as DY


def _cands(ref, yes, no):
    tot = np.array([yes, no, 0.3])
    p = np.exp(tot - tot.max())
    return {"candidates": ["YES", "NO", "UNCERTAIN"], "log_prob": tot.tolist(),
            "probabilities": (p / p.sum()).tolist(), "argmax": int(np.argmax(tot)),
            "answer": ["YES", "NO", "UNCERTAIN"][int(np.argmax(tot))]}


def _records(seed, shift=0.0, n_patients=12):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n_patients):
        for s in range(2):                                   # two studies per patient
            for obs in ("edema", "pneumonia"):
                ref = "YES" if (i + s) % 2 else "NO"
                for cond in ("correct_image", "no_image", "neutral_image", "random_image"):
                    yes = rng.normal(1.0 if ref == "YES" else -1.0, 0.5)
                    no = -yes + rng.normal(0, 0.3)
                    if cond != "correct_image":
                        yes, no = yes * 0.2 + rng.normal(0, 0.7) + shift, no * 0.2 + rng.normal(0, 0.7)
                    if ref == "YES":
                        r = _cands(ref, yes, no)
                    else:
                        r = _cands(ref, yes, no)
                    out.append({"study_id": f"s{i}{s}", "patient_id": f"p{i}", "observation": obs,
                                "condition": cond, "reference": ref, "non_target_eligible": ["edema"], **r})
    return out


def test_identity_is_exact_and_intervals_are_paired_and_clustered():
    conds = ("correct_image", "no_image", "neutral_image", "random_image")
    fs = DY.FactSet({"t0": _records(1), "t1": _records(1, shift=0.4)}, conds)
    assert fs.n == 48 and fs.n_dropped == 0 and len(fs.patients) == 12
    c = fs.contrast("t0", "t1", "no_image")
    assert c["identity_max_abs_residual"] < 1e-12
    assert c["dA"]["mean"] == 0.0                                   # identical correct-image records
    b0, b1 = (fs.vec[(l, "no_image", "logp_norm")] for l in ("t0", "t1"))
    assert c["dB"]["mean"] == pytest.approx((b1 - b0).mean())   # paired per-fact difference
    assert c["dB"]["mean"] != 0.0                                   # the control records moved
    assert c["dV"]["mean"] == pytest.approx(-c["dB"]["mean"])
    assert c["dA"]["n"] == c["dB"]["n"] == 48 and c["dA"]["n_patients"] == 12
    assert c["dA"]["ci95"] == [0.0, 0.0]                            # paired: no difference, no width
    assert c["dV"]["ci95"][0] <= c["dV"]["mean"] <= c["dV"]["ci95"][1]
    # a fact missing one condition at one checkpoint is dropped everywhere
    partial = [r for r in _records(1) if not (r["study_id"] == "s00" and r["condition"] == "random_image")]
    fs2 = DY.FactSet({"t0": partial, "t1": _records(1, 0.4)}, conds)
    assert fs2.n == 46 and fs2.n_dropped == 2 and "s00" not in set(fs2.study)
    # strata and per-observation blocks carry their own counts
    strat = fs.strata(lambda m: fs.accuracy("t1", "correct_image", m))
    assert set(strat) == {"YES", "NO"} and strat["YES"]["n"] == 24
    per = fs.per_observation(lambda m: fs.accuracy("t1", "correct_image", m))
    assert set(per) == {"edema", "pneumonia"} and per["edema"]["n"] == 24
    mac = fs.macro(np.ones(fs.n), n_boot=50)
    assert mac["macro"] == 1.0 and mac["n_observations"] == 2
    assert fs.level("t1", "neutral_image")["V"]["n"] == 48


def test_a_reference_that_changes_between_checkpoints_is_refused():
    conds = ("correct_image", "no_image", "neutral_image", "random_image")
    t1 = _records(1)
    t1[0] = {**t1[0], "reference": "YES" if t1[0]["reference"] == "NO" else "NO"}
    try:
        DY.FactSet({"t0": _records(1), "t1": t1}, conds)
    except ValueError as err:
        assert "reference differs" in str(err)
    else:
        raise AssertionError("expected ValueError")


def test_matched_pairs_use_connected_patient_clusters_and_disturbance_counts_known_truth():
    recs = [{"condition": "matched_opposite_image", "study_id": "a", "image_study_id": "b", "pair_id": "P1"},
            {"condition": "matched_opposite_image", "study_id": "b", "image_study_id": "c", "pair_id": "P2"}]
    cl = DY.clusters_of_pairs(recs)
    assert cl["P1"] == cl["P2"]                                   # a-b-c is one component
    pairs = [{"pair_id": "P1", "sensitivity": 0.2}, {"pair_id": "P2", "sensitivity": 0.4}]
    s = DY.sensitivity(pairs, cl, n_boot=20)
    assert s["mean"] == pytest.approx(0.3) and s["n_pairs"] == 2 and s["n_clusters"] == 1
    conds = ("correct_image", "no_image", "neutral_image", "random_image")
    recs = _records(3)
    d = DY.disturbance(recs, "random_image", n_boot=20)
    assert d["n_observations"] == 24 and d["n_patients"] == 12 and 0 <= d["mean"] <= 1
    d0 = DY.disturbance(recs, "correct_image")                  # a condition against itself: no change
    assert d0["mean"] == 0.0 and d0["n_observations"] == 24
