"""Router + repair matrix + state memory invariants (spec §19 router tests)."""
import pytest

from factroute.routing.router import (uniform_router, random_router,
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
    gate = matrix_has_stable_differences(m, min_gap=0.05, min_n=1)
    assert gate["passes"]


def test_gate_blocks_when_no_difference():
    m = repair_matrix([
        {"state": "acquisition", "supervision": "a", "before_ok": False, "after_ok": True},
        {"state": "acquisition", "supervision": "b", "before_ok": False, "after_ok": True},
    ])
    assert not matrix_has_stable_differences(m, min_gap=0.05, min_n=1)["passes"]


def test_testset_leakage_assert():
    with pytest.raises(AssertionError):
        repair_matrix_router(["fact"], {"acquisition": 1.0},
                             repair_by_task={"test": {}}, damage_by_task={})


def test_unknown_state_falls_back_to_uniform():
    w = repair_matrix_router(["a", "b"], {"acquisition": 1.0},
                             repair_by_task={"a": {}}, damage_by_task={"a": {}})
    assert check_routing_invariants(w) and w == uniform_router(["a", "b"])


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
