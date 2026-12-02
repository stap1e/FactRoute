"""Repair-matrix analysis and the formal H3 gate (task I): the pre-treatment
contract, rate definitions and populations, paired patient-clustered bootstrap,
multiplicity, the gate verdicts, clustering quantities and power planning."""
import numpy as np
import pytest

from factroute.analysis import repair_matrix_analysis as RA

STATE = "utilization"


def make(n_patients, per_patient, arm_rates, seed=0, state=STATE, damage=0.2, right_fraction=0.3):
    """Records from a shared starting checkpoint. Each fact is initially right
    with `right_fraction` (the SAME under every arm: pre-treatment is fixed);
    a right fact breaks with `damage`, a wrong one is repaired with the arm's
    rate; a patient's facts share one random draw (strong clustering)."""
    rng = np.random.default_rng(seed)
    recs = []
    for p in range(n_patients):
        shared = rng.random()
        for k in range(per_patient):
            right = rng.random() < right_fraction
            for arm, rate in arm_rates.items():
                luck = shared * 0.9 + rng.random() * 0.1
                after = (luck >= damage) if right else (luck < rate)
                recs.append({"study_id": f"s{p}_{k}", "patient_id": f"p{p}",
                             "observation": "o", "arm": arm, "state": state,
                             "before_ok": bool(right), "after_ok": bool(after)})
    return recs


# ------------------------------------------------------------- the contract
def test_every_arm_must_see_the_same_facts_in_the_same_pretreatment_state():
    good = make(3, 2, {"A": 0.6, "B": 0.3})
    assert RA.check_common_pretreatment(good, ["A", "B"]) is True
    drift = [dict(r) for r in good]
    flip = next(r for r in drift if r["arm"] == "B")
    flip["before_ok"] = not flip["before_ok"]                # the two arms disagree after the start
    with pytest.raises(ValueError, match="pre-treatment"):
        RA.check_common_pretreatment(drift, ["A", "B"])
    restated = [dict(r) for r in good]
    next(r for r in restated if r["arm"] == "A")["state"] = "acquisition"
    with pytest.raises(ValueError, match="pre-treatment"):
        RA.check_common_pretreatment(restated, ["A", "B"])
    with pytest.raises(ValueError, match="every arm"):
        RA.check_common_pretreatment(good[:-1], ["A", "B"])
    with pytest.raises(ValueError, match="not in the comparison"):
        RA.check_common_pretreatment(good, ["A"])


def test_damage_is_measured_on_the_initially_correct_population():
    recs = []
    for i in range(2):                                   # initially wrong: one repaired
        recs.append({"study_id": f"w{i}", "patient_id": f"pw{i}", "observation": "o", "arm": "A",
                     "state": STATE, "before_ok": False, "after_ok": i == 0})
    for i in range(2):                                   # initially right: one damaged
        recs.append({"study_id": f"r{i}", "patient_id": f"pr{i}", "observation": "o", "arm": "A",
                     "state": STATE, "before_ok": True, "after_ok": i == 0})
    c = RA.cell_counts(recs, "A", STATE)
    assert (c["n_wrong"], c["n_right"], c["fixed"], c["broke"]) == (2.0, 2.0, 1.0, 1.0)
    (rates,) = RA.matrix(recs, ["A"])["A"].values()
    assert rates["repair_rate"] == 0.5 and rates["damage_rate"] == 0.5   # separate denominators
    assert rates["net_repaired_fraction"] == 0.0 and rates["utility"] == 0.25
    assert rates["repair_ci95"][0] < 0.5 < rates["repair_ci95"][1]
    assert RA.wilson(0, 0) == (None, None)
    lo, hi = RA.wilson(10, 10)
    assert lo == pytest.approx(0.7225, abs=0.001) and hi == 1.0


# --------------------------------------------------- paired clustered bootstrap
def test_clustered_data_gives_wider_intervals_than_independent_facts():
    clustered = make(200, 4, {"A": 0.7, "B": 0.3}, seed=1)
    tight = make(800, 1, {"A": 0.7, "B": 0.3}, seed=1)          # one fact per patient
    rc = RA.paired_gap_bootstrap(clustered, "A", "B", STATE, "repair_rate", n_boot=800, seed=1)
    rt = RA.paired_gap_bootstrap(tight, "A", "B", STATE, "repair_rate", n_boot=800, seed=1)
    assert rc["point"] == pytest.approx(0.4, abs=0.15) and rc["point"] == pytest.approx(rt["point"], abs=0.2)
    width = lambda r: r["ci95"][1] - r["ci95"][0]                 # noqa: E731
    assert width(rc) > width(rt) * 1.3                             # clustering is paid for
    assert rc["n_clusters"] == 200 and rc["cluster"] == "patient"
    assert RA.paired_gap_bootstrap(clustered, "A", "B", "other")["status"] == "NO_DATA"
    # the pairing: both arms are always scored on the same resampled facts
    rng = np.random.default_rng(0)
    t = RA._pack(clustered)
    w = RA._draw_weights(t, rng)
    a = RA._cell(t, "A", STATE, w)["n_wrong"]
    b = RA._cell(t, "B", STATE, w)["n_wrong"]
    assert a == b


def test_holm_adjusts_and_monotonic():
    adj = RA.holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.5})
    assert adj == {"a": 0.04, "c": 0.09, "b": 0.09, "d": 0.5}      # x4, x3, x2 (running max), x1
    assert adj["a"] <= adj["b"] == adj["c"] <= adj["d"] and RA.holm({}) == {}


def test_simultaneous_max_statistic_separates_null_from_effect():
    null = make(120, 3, {"A": 0.4, "B": 0.4, "C": 0.4}, seed=2)
    effect = make(120, 3, {"A": 0.8, "B": 0.2, "C": 0.5}, seed=2)
    p_null = RA.simultaneous_permutation_test(null, ["A", "B", "C"], [STATE], n_perm=200, seed=1)
    p_eff = RA.simultaneous_permutation_test(effect, ["A", "B", "C"], [STATE], n_perm=200, seed=1)
    assert p_null["p_simultaneous"] >= 0.2 and p_null["observed_max_gap"] < 0.15
    assert p_eff["p_simultaneous"] <= 0.01 and p_eff["observed_max_gap"] > 0.4


# ------------------------------------------------------------ ICC and power
def test_intraclass_correlation_and_design_effect():
    clustered = make(400, 4, {"A": 0.5}, seed=3)
    single = make(1600, 1, {"A": 0.5}, seed=3)
    c, s = RA.intra_cluster_correlation(clustered), RA.intra_cluster_correlation(single)
    assert c["icc"] > 0.3 and c["design_effect"] > 1.5 and c["effective_sample_size"] < 1600 * 0.7
    assert s["icc"] is None                                   # no cluster with two facts
    assert RA.intra_cluster_correlation(single + [])["note"]


def test_power_grows_with_n_and_effect_and_matches_its_own_inverse():
    base = dict(baseline_wrong_rate=0.3, icc=0.05, mean_cluster_size=4.0, pairing_rho=0.5)
    p_small = RA.power_paired_cluster(500, repair_a=0.3, repair_b=0.4, **base)
    p_mid = RA.power_paired_cluster(2000, repair_a=0.3, repair_b=0.4, **base)
    p_large = RA.power_paired_cluster(8000, repair_a=0.3, repair_b=0.4, **base)
    p_big_delta = RA.power_paired_cluster(8000, repair_a=0.3, repair_b=0.6, **base)
    assert 0 < p_small["power"] < p_mid["power"] < p_large["power"] <= p_big_delta["power"]
    assert p_big_delta["power"] > 0.99
    assert RA.power_paired_cluster(2000, repair_a=0.3, repair_b=0.3, **base)["power"] < 0.06
    # clustering costs power; pairing gains power
    assert RA.power_paired_cluster(2000, repair_a=0.3, repair_b=0.45, icc=0.2, mean_cluster_size=4,
                                   pairing_rho=0.0, baseline_wrong_rate=0.3)["power"] < \
           RA.power_paired_cluster(2000, repair_a=0.3, repair_b=0.45, icc=0.0, mean_cluster_size=4,
                                   pairing_rho=0.5, baseline_wrong_rate=0.3)["power"]
    n80 = RA.facts_for_power(0.8, 0.3, 0.3, 0.45)
    assert 0.75 <= RA.power_paired_cluster(n80, 0.3, 0.3, 0.45)["power"] <= 0.82
    assert RA.facts_for_power(0.8, 0.3, 0.3, 0.3) is None
    table = RA.power_table(deltas=(0.1,), ns=(1000, 2000), baseline_wrong_rate=0.3, repair_a=0.3)
    assert [r["n_facts_per_arm"] for r in table] == [1000, 2000] and table[0]["power"] < table[1]["power"]


def test_simulation_agrees_on_the_direction_of_power():
    big = RA.simulate_power(160, 0.6, 0.3, 0.75, n_sims=12, n_boot=120, seed=1)
    none = RA.simulate_power(160, 0.6, 0.3, 0.30, n_sims=12, n_boot=120, seed=1)
    assert big["simulated_power"] > none["simulated_power"] + 0.3


# --------------------------------------------------- analysis, recommendation, gate
def test_analysis_recommends_the_fixed_method_only_when_one_arm_dominates():
    dominates = make(300, 3, {"A": 0.8, "B": 0.2}, seed=4)
    an = RA.analyze(dominates, ["A", "B"], n_boot=600, seed=1)
    assert an["recommendation"]["verdict"] == "single_arm_dominates"
    assert an["recommendation"]["arm"] == "A"
    assert an["comparisons"]["A|B|utilization|utility"]["ci95"][0] > 0.4
    assert an["holm_adjusted_p"]["A|B|utilization|utility"] < 0.01
    assert an["state_by_arm_interaction"]["ranking_identical_across_states"] is True
    null = make(300, 3, {"A": 0.5, "B": 0.5}, seed=13)
    an0 = RA.analyze(null, ["A", "B"], n_boot=600, seed=1)
    assert an0["recommendation"]["verdict"] in ("no_state_interaction",
                                               "one_arm_best_but_not_significant")
    assert an0["comparisons"]["A|B|utilization|utility"]["ci95"][0] < 0 < \
        an0["comparisons"]["A|B|utilization|utility"]["ci95"][1]
    assert an0["clustering"]["icc"] > 0.2 and an0["class_balance"]["n_patients"] == 300


def test_formal_gate_needs_stated_thresholds_and_never_passes_on_thin_data():
    thin = RA.analyze(make(20, 2, {"A": 0.9, "B": 0.1}, seed=6), ["A", "B"], n_boot=200, seed=1)
    with pytest.raises(ValueError, match="explicitly"):
        RA.formal_gate(thin, min_gap=0.05, min_facts_per_cell=None, min_patients_per_cell=10,
                       min_seeds=1)
    g = RA.formal_gate(thin, min_gap=0.05, min_facts_per_cell=200, min_patients_per_cell=100,
                       min_seeds=1)
    assert g["verdict"] == "INSUFFICIENT_SAMPLE" and g["reasons"]      # a huge point gap is not enough
    g2 = RA.formal_gate(thin, min_gap=0.05, min_facts_per_cell=10, min_patients_per_cell=5,
                        min_seeds=3, seeds_analysed=1)
    assert g2["verdict"] == "INSUFFICIENT_SAMPLE" and "seeds analysed 1 < 3" in g2["reasons"]
    enough = RA.analyze(make(400, 3, {"A": 0.85, "B": 0.15}, seed=7), ["A", "B"], n_boot=800, seed=1)
    g3 = RA.formal_gate(enough, min_gap=0.05, min_facts_per_cell=200, min_patients_per_cell=100,
                        min_seeds=1)
    assert g3["verdict"] == "PASS" and g3["best_utility_gap"]["ci95_low"] >= 0.05
    null = RA.analyze(make(400, 3, {"A": 0.5, "B": 0.5}, seed=8), ["A", "B"], n_boot=800, seed=1)
    g4 = RA.formal_gate(null, min_gap=0.05, min_facts_per_cell=200, min_patients_per_cell=100,
                        min_seeds=1)
    assert g4["verdict"] == "NO_STABLE_DIFFERENCE"


# ------------------------------------------------ generalization strata (task §16)
def test_strata_are_defined_from_train_statistics_only():
    from conftest import make_entry
    from factroute.analysis import strata as ST

    def entry(sid, positive, split="train"):
        e = make_entry(split=split, study=sid, patient="p" + sid,
                       labels={"no_finding": 1.0, **{c: 1.0 for c in positive}})
        e.image_paths = [f"{sid}.png"]
        return e

    train = [entry(f"t{i}", ["pneumonia"]) for i in range(90)]            # common
    train += [entry(f"t{j}", ["pneumonia", "fracture"]) for j in range(90, 92)]   # 2 / 92 = rare
    val = [entry("v1", ["pneumonia"], "val"), entry("v2", ["pneumonia", "fracture"], "val"),
           entry("v3", ["edema", "atelectasis"], "val"), entry("v4", [], "val")]
    rare = ST.rare_combinations(train, rare_max_frequency=0.05)
    assert rare == {frozenset({"pneumonia", "fracture"})}
    m = ST.build_strata(train, val, rare_max_frequency=0.05)
    s = m["strata"]
    assert s["rare_combination"]["study_ids"] == ["v2", "v3"]     # rare in train, or never seen
    assert s["normal"]["study_ids"] == ["v4"] and s["abnormal"]["study_ids"] == ["v1", "v2", "v3"]
    assert s["ordinary"]["n_studies"] == 4 and m["definitions_from"] == "train only"
    assert s["normal"]["confounders"]["projection"] == {"PA": 1}
    assert s["abnormal"]["confounders"]["positive_prevalence"]["pneumonia"] == round(2 / 3, 4)
    # the definitions do not move when the evaluation labels change
    val2 = [entry("v1", ["fracture", "pneumonia"], "val"), entry("v4", [], "val")]
    assert ST.build_strata(train, val2, rare_max_frequency=0.05)["n_rare_combinations_in_train"] == \
        m["n_rare_combinations_in_train"] == 1
    assert s["iu_frontal_only"]["status"] == "NOT_APPLICABLE"
    assert s["independent_visual_evaluation"]["status"] == "UNAVAILABLE"
    iu = ST.build_strata(train, val, dataset="iu_xray")
    assert iu["strata"]["iu_frontal_only"]["status"] == "BLOCKED"
    with pytest.raises(ValueError, match="ONE evaluation split"):
        ST.build_strata(train, val + [entry("x", [], "test")])
    with pytest.raises(ValueError, match="training entries"):
        ST.build_strata([], val)
