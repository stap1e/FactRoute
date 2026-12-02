"""Router + repair matrix + state memory invariants (spec §19 router tests).

The H3 gate tests pin the review CR-08 statistics: point estimates never open
the gate, null data never opens it, a large effect does."""
import pytest

from factroute.routing.router import (uniform_router, random_router, rates_from_matrix,
                                      repair_matrix_router, repair_matrix_weights,
                                      reverse_router, check_routing_invariants)
from factroute.routing.repair_matrix import repair_matrix, matrix_has_stable_differences
from factroute.routing.evidence_state import evidence_state, gate_supervision
from factroute.routing.learning_state import learning_state_distribution
from factroute.routing.state_memory import StateMemory
from conftest import make_fact


def test_uniform_normalized():
    w = uniform_router(["report", "fact", "align", "verify"])
    assert check_routing_invariants(w)


def test_random_nonnegative_normalized():
    w = random_router(["a", "b", "c"], seed=7)
    assert check_routing_invariants(w)


def test_weights_nonnegative_even_when_eta_dominates():
    w = repair_matrix_weights({"acquisition": 1.0}, {"acquisition": 0.1},
                              {"acquisition": 0.9}, eta=10)
    assert w == 0.0


def _draw(n_per_cell, arms, p, states=2, seed=0):
    """n_per_cell facts per (state, arm); a fact starts wrong w.p. 0.5 and arm k
    repairs a fraction p[k] of its initially-wrong facts, damaging none."""
    import numpy as np
    rng = np.random.default_rng(seed)
    tr = []
    for s in range(n_per_cell):
        for st in range(states):
            before = bool(rng.random() < 0.5)
            for k, arm in enumerate(arms):
                tr.append({"study_id": f"p{s // 3}", "state": f"s{st}", "supervision": arm,
                           "before_ok": before, "after_ok": bool(before or rng.random() < p[k])})
    return tr


def test_repair_matrix_math():
    trans = [
        {"state": "acquisition", "supervision": "fact", "before_ok": False, "after_ok": True},
        {"state": "acquisition", "supervision": "fact", "before_ok": False, "after_ok": False},
        {"state": "acquisition", "supervision": "report", "before_ok": False, "after_ok": False},
        {"state": "utilization", "supervision": "report", "before_ok": False, "after_ok": True},
        {"state": "utilization", "supervision": "report", "before_ok": True, "after_ok": False},
    ]
    m = repair_matrix(trans)
    assert m["fact"]["acquisition"]["repair_rate"] == 0.5
    assert m["report"]["acquisition"]["repair_rate"] == 0.0
    assert m["report"]["utilization"]["damage_rate"] == 1.0
    assert m["report"]["utilization"]["net_repaired_fraction"] == 0.0     # one fixed, one broke


def test_gate_never_passes_on_point_estimates_alone():
    m = repair_matrix([{"state": "s", "supervision": "a", "before_ok": False, "after_ok": True}] * 400)
    gate = matrix_has_stable_differences(m, min_gap=0.05, smoke_min_n=20)
    assert gate["passes"] is False and "point estimates" in gate["reason"]


def test_gate_does_not_open_on_noise():
    """v1 passed 100% of null draws at its own min_n=20 (review CR-08)."""
    import numpy as np
    arms = ["report", "fact", "align", "verify"]
    passes = sum(matrix_has_stable_differences(
        transitions=_draw(20, arms, [0.3] * 4, seed=s), n_boot=300, seed=s, smoke_min_n=20)["passes"]
        for s in range(25))
    assert passes == 0


def test_gate_opens_on_a_large_clustering_robust_effect():
    arms = ["report", "fact"]
    gate = matrix_has_stable_differences(
        transitions=_draw(3000, arms, [0.2, 0.6], seed=3), metric="repair_rate",
        min_gap=0.05, smoke_min_n=20, n_boot=400, seed=1)
    assert gate["passes"] is True and gate["ci95_low"] >= 0.05
    assert gate["point_gaps"]["s0"] == pytest.approx(0.4, abs=0.05)


def test_gate_refuses_test_split_transitions():
    tr = _draw(50, ["a", "b"], [0.2, 0.2])
    tr[0]["split"] = "test"
    with pytest.raises(AssertionError, match="calibration split"):
        matrix_has_stable_differences(transitions=tr, smoke_min_n=20)
    with pytest.raises(ValueError, match="smoke_min_n"):          # no silent default of 20
        matrix_has_stable_differences(transitions=_draw(50, ["a", "b"], [0.2, 0.2]))


def test_router_refuses_unstated_or_test_calibration_split():
    with pytest.raises(AssertionError, match="calibration_split"):
        repair_matrix_router(["fact"], {"acquisition": 1.0},
                             repair_by_task={"fact": {}}, damage_by_task={"fact": {}})
    with pytest.raises(AssertionError, match="test-set leakage"):
        repair_matrix_router(["fact"], {"acquisition": 1.0},
                             repair_by_task={"fact": {}}, damage_by_task={"fact": {}},
                             calibration_split="test")


def test_router_composes_with_repair_matrix_and_preserves_unknown():
    trans = ([{"state": "acquisition", "supervision": "fact", "before_ok": False, "after_ok": True}] * 9 +
             [{"state": "acquisition", "supervision": "fact", "before_ok": False, "after_ok": False}] * 3 +
             [{"state": "acquisition", "supervision": "fact", "before_ok": True, "after_ok": True}] * 8 +
             [{"state": "acquisition", "supervision": "report", "before_ok": False, "after_ok": True}] * 3 +
             [{"state": "acquisition", "supervision": "report", "before_ok": False, "after_ok": False}] * 9 +
             [{"state": "acquisition", "supervision": "report", "before_ok": True, "after_ok": True}] * 8)
    matrix = repair_matrix(trans)
    repair = rates_from_matrix(matrix, "repair_rate")
    damage = rates_from_matrix(matrix, "damage_rate")
    assert repair["fact"]["acquisition"] == 0.75 and damage["report"]["acquisition"] == 0.0
    w = repair_matrix_router(["report", "fact"], {"acquisition": 1.0}, repair, damage,
                             calibration_split="val")
    assert check_routing_invariants(w) and w["fact"] == pytest.approx(0.75, abs=1e-6)
    # half the state mass is unmeasured -> the routing is pulled half-way to uniform
    half = repair_matrix_router(["report", "fact"], {"acquisition": 0.5, "unmeasured": 0.5},
                                repair, damage, calibration_split="val")
    assert w["fact"] > half["fact"] > 0.5
    assert repair_matrix_router(["a", "b"], {"acquisition": 1.0}, repair_by_task={"a": {}},
                                damage_by_task={"a": {}}, calibration_split="train") == \
        uniform_router(["a", "b"])


def test_reverse_router_inverts():
    good = {"a": 0.9, "b": 0.1}
    rev = reverse_router(["a", "b"], good)
    assert check_routing_invariants(rev)
    assert rev["b"] > rev["a"]


def test_evidence_gate_states():
    f = make_fact(required_evidence="prior_image", evidence_availability="unavailable")
    assert evidence_state(f) == "unavailable"
    assert gate_supervision(f, "unavailable")["supervise"] is False
    f2 = make_fact(evidence_availability="unknown", required_evidence="unknown")
    g = gate_supervision(f2, "unknown")
    assert g["supervise"] is True       # unknown is NOT dropped (no confidence dodge)


def test_learning_state_unclassified_for_unreliable():
    d = learning_state_distribution([True, False], [False, True], label_reliable=False)
    assert d["unclassified"] == 1.0


def test_state_memory_no_future_info(tmp_path):
    mem = StateMemory(str(tmp_path / "m.json"))
    mem.append("ckpt_b", step=200, states={})
    mem.save()
    with pytest.raises(AssertionError):
        mem.assert_no_future_info(current_step=100)
    mem.assert_no_future_info(current_step=300)
