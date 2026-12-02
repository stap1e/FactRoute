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


def test_pair_clusters_merge_same_patient_across_distinct_studies():
    # Two different studies (s1, s2) of patient P_SHARED in two pairs must merge into 1 cluster.
    recs = [
        {"condition": "matched_opposite_image", "study_id": "s1", "patient_id": "P_SHARED",
         "image_study_id": "s3", "image_patient_id": "P_OTHER_A", "pair_id": "P1"},
        {"condition": "matched_opposite_image", "study_id": "s2", "patient_id": "P_SHARED",
         "image_study_id": "s4", "image_patient_id": "P_OTHER_B", "pair_id": "P2"},
        {"condition": "matched_opposite_image", "study_id": "s5", "patient_id": "P_ISO_1",
         "image_study_id": "s6", "image_patient_id": "P_ISO_2", "pair_id": "P3"},
    ]
    cl = DY.clusters_of_pairs(recs)
    assert cl["P1"] == cl["P2"] and cl["P1"] != cl["P3"]


def test_pair_discrimination_and_matched_disturbance_and_contrasts():
    def _rec(study, pat, cond, obs, target, role, pid, img_s, img_p, lp, nt=None):
        lsm = DY.log_softmax(lp)
        probs = [float(np.exp(x)) for x in lsm]
        return {"study_id": study, "patient_id": pat, "condition": cond, "observation": obs,
                "target": target, "study_role": role, "pair_id": pid, "image_study_id": img_s,
                "image_patient_id": img_p, "reference": "YES", "candidates": ["YES", "NO", "UNCERTAIN"],
                "log_prob": lp, "probabilities": probs, "answer": ["YES", "NO", "UNCERTAIN"][int(np.argmax(lp))],
                "non_target_eligible": nt or []}

    # Checkpoint 0: pair P1 has positive > negative; non-target edema shifts slightly
    r0 = [
        _rec("s1", "p1", "correct_image", "pneumonia", None, None, None, "s1", "p1", [-0.2, -2.0, -4.0]),
        _rec("s1", "p1", "matched_opposite_image", "pneumonia", "pneumonia", "positive", "P1", "s2", "p2", [-2.0, -0.2, -4.0], ["edema"]),
        _rec("s1", "p1", "correct_image", "edema", None, None, None, "s1", "p1", [-0.5, -1.5, -4.0]),
        _rec("s1", "p1", "matched_opposite_image", "edema", "pneumonia", "positive", "P1", "s2", "p2", [-0.6, -1.4, -4.0], ["edema"]),
    ]
    # Checkpoint 1: discrimination gets larger, disturbance stays finite
    r1 = [
        _rec("s1", "p1", "correct_image", "pneumonia", None, None, None, "s1", "p1", [-0.1, -3.0, -5.0]),
        _rec("s1", "p1", "matched_opposite_image", "pneumonia", "pneumonia", "positive", "P1", "s2", "p2", [-3.0, -0.1, -5.0], ["edema"]),
        _rec("s1", "p1", "correct_image", "edema", None, None, None, "s1", "p1", [-0.5, -1.5, -4.0]),
        _rec("s1", "p1", "matched_opposite_image", "edema", "pneumonia", "positive", "P1", "s2", "p2", [-0.5, -1.5, -4.0], ["edema"]),
    ]
    pd0 = DY.pair_discrimination(r0, n_boot=30)
    assert pd0["overall"]["n_pairs"] == 1 and pd0["overall"]["n_unique_patients"] == 2
    assert pd0["overall"]["D_logp_norm"]["mean"] > 0 and pd0["overall"]["pairwise_accuracy_strict"]["mean"] == 1.0
    pdc = DY.pair_discrimination_contrast(r0, r1, n_boot=30)
    assert pdc["overall"]["dD_logp_norm"]["mean"] > 0 and pdc["overall"]["dS_prob"]["mean"] > 0
    dm0 = DY.disturbance(r0, DY.MATCHED_OPPOSITE, n_boot=30, kind="p_yes")
    dm1 = DY.disturbance(r1, DY.MATCHED_OPPOSITE, n_boot=30, kind="p_yes")
    assert dm0["n_observations"] == 1 and dm0["n_pairs"] == 1 and dm0["mean"] > 0
    assert dm1["mean"] == pytest.approx(0.0)
    dc = DY.disturbance_contrast(r0, r1, DY.MATCHED_OPPOSITE, n_boot=30, kind="p_yes")
    assert dc["mean"] == pytest.approx(-dm0["mean"])


def test_report_contrast_computes_clustered_chexbert_f1_diff():
    import importlib.util
    from conftest import make_entry
    spec = importlib.util.spec_from_file_location("phase3a_analyze", "scripts/phase3a_analyze.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    entries = {f"s{i}": make_entry(patient=f"p{i // 2}", study=f"s{i}") for i in range(6)}
    ref_vec = [1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    pred_a = [0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    pred_b = [1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    run_a = {"label": "t0",
             "report_losses": [{"study_id": s, "loss": 2.0, "sup_tokens": 10} for s in entries],
             "gens": [{"study_id": s, "prediction": "normal lungs", "reference": "cardiomegaly and edema"} for s in entries],
             "clin": [{"pred": pred_a, "ref": ref_vec} for _ in entries]}
    run_b = {"label": "t1",
             "report_losses": [{"study_id": s, "loss": 1.0, "sup_tokens": 10} for s in entries],
             "gens": [{"study_id": s, "prediction": "cardiomegaly and edema", "reference": "cardiomegaly and edema"} for s in entries],
             "clin": [{"pred": pred_b, "ref": ref_vec} for _ in entries]}
    rc = mod._report_contrast(run_a, run_b, entries, n_boot=40, seed=2026)
    assert rc["report_loss_diff"]["mean"] == pytest.approx(-1.0)
    assert rc["chexbert_macro_f1_diff"]["mean"] > 0.0
    assert rc["chexbert_micro_f1_diff"]["mean"] > 0.0
    assert rc["chexbert_macro_f1_diff"]["ci95"][0] <= rc["chexbert_macro_f1_diff"]["mean"] <= rc["chexbert_macro_f1_diff"]["ci95"][1]


def test_report_block_concentration_counts_header_only_outputs_by_view():
    import importlib.util
    spec = importlib.util.spec_from_file_location("phase3a_analyze", "scripts/phase3a_analyze.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    stock = "The lungs are clear. No acute osseous abnormalities."
    gens = [{"study_id": "s1", "prediction": stock, "reference": "clear"},
            {"study_id": "s2", "prediction": stock, "reference": "clear"},
            {"study_id": "s3", "prediction": "Portable AP upright chest film ___ at 10:55 is submitted.", "reference": "edema"},
            {"study_id": "s4", "prediction": "Cardiomegaly with mild edema.", "reference": "cardiomegaly"}]
    facts = {"s1": {"no_finding": "YES"}, "s2": {"no_finding": None, "edema": "YES"},
             "s3": {"edema": "YES"}, "s4": {"cardiomegaly": "YES"}}
    views = {"s1": ["PA"], "s2": ["AP"], "s3": ["AP"], "s4": ["AP", "LATERAL"]}
    c = mod.report_block({"gens": gens, "clin": None}, facts, views)["concentration"]
    assert c["status"] == "POST_HOC_DESCRIPTIVE"
    assert c["n_distinct_outputs"] == 3 and c["top1_share"] == 0.5 and c["top3_share"] == 1.0
    assert c["header_only"]["n"] == 1 and c["header_only"]["header_only_by_view"] == {"AP": 1}
    assert c["header_only"]["studies_by_view"] == {"AP": 3, "PA": 1}
    assert c["top1_output"]["references"] == {"n_with_facts": 2, "reference_no_finding_YES": 1,
                                              "reference_other_positive": 1}
    assert c["header_only_references"]["reference_other_positive"] == 1
    # without the optional inputs the summaries are simply absent
    assert mod.report_block({"gens": gens, "clin": None})["concentration"]["header_only"]["studies_by_view"] is None
    assert mod._header_only("Portable supine chest radiograph ___ at 13:13 is submitted.")
    assert not mod._header_only("Portable AP chest film ___ at 10:55 is submitted. The lungs are clear.")


def test_analyse_population_writes_one_checkpoint_block_per_run():
    """Regression: the per-checkpoint block must be built for every run, with and
    without the study table that feeds the post-hoc concentration block."""
    import importlib.util
    from conftest import make_entry
    spec = importlib.util.spec_from_file_location("phase3a_analyze", "scripts/phase3a_analyze.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    studies = sorted({r["study_id"] for r in _records(1)})
    patients = {r["study_id"]: r["patient_id"] for r in _records(1)}
    runs = {lb: {"label": lb, "records": _records(1, shift=0.1 * k), "report_losses": [], "gens": None,
                 "clin": None, "summary": {}, "studies": studies}
            for k, lb in enumerate(("t0", "t1", "t2"))}
    for entries in (None, {s: make_entry(patient=patients[s], study=s) for s in studies}):
        res, _ = mod.analyse_population(runs, {"t0": 0.0, "t1": 0.5, "t2": 1.0}, None, "synthetic",
                                        n_boot=20, seed=2026, entries_by_study=entries)
        assert sorted(res["checkpoints"]) == ["t0", "t1", "t2"]
        assert all(res["checkpoints"][lb]["records"] > 0 for lb in runs)
        assert all(res["checkpoints"][lb]["report"]["status"] == "NOT_AVAILABLE" for lb in runs)


def test_report_contrast_reports_the_chexbert_change_without_header_only_outputs():
    import importlib.util
    from conftest import make_entry
    spec = importlib.util.spec_from_file_location("phase3a_analyze", "scripts/phase3a_analyze.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    entries = {f"s{i}": make_entry(patient=f"p{i}", study=f"s{i}") for i in range(6)}
    ref_vec = [1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    pred = [1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]

    def run(preds, texts):
        return {"label": "x", "report_losses": [],
                "clin": [{"pred": p, "ref": ref_vec} for p in preds],
                "gens": [{"study_id": s, "prediction": t, "reference": "x"} for s, t in zip(entries, texts)]}

    header = "Portable AP upright chest film ___ at 10:55 is submitted."
    ra = run([pred] * 6, ["findings"] * 6)
    rb = run([[0] * 14] + [pred] * 5, [header] + ["findings"] * 5)
    rc = mod._report_contrast(ra, rb, entries, n_boot=20, seed=2026)
    wo = rc["chexbert_diff_without_header_only"]
    assert wo["status"] == "POST_HOC_DESCRIPTIVE" and wo["n_excluded"] == 1 and wo["n_studies"] == 5
    assert wo["macro_f1"] == pytest.approx(0.0, abs=1e-12)     # the remaining studies are identical
    assert rc["chexbert_macro_f1_diff"]["mean"] < 0.0          # with the header-only study the F1 falls
