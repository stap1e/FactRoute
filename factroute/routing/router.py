"""Routers (spec §14.2): Uniform / Random / Repair-matrix / Reverse.

Only the TRIVIAL routers exist now. The repair-matrix router's weight
formula is implemented as a pure function but must be fed a matrix from the
CALIBRATION split only (asserted); the trainable/state-aware router is
Phase-4 and NOT implemented (spec §22 prohibition).
"""
import random


def uniform_router(tasks):
    return {t: 1.0 / len(tasks) for t in tasks}


def random_router(tasks, seed=2026, minimum=0.05):
    rnd = random.Random(seed)
    w = [rnd.random() + minimum for _ in tasks]
    s = sum(w)
    return {t: x / s for t, x in zip(tasks, w)}


def repair_matrix_weights(state_dist, repair, damage, eta=0.5):
    """w_{i,f,k} ∝ Σ_s p(s|i,f) (M_{s,k} − η D_{s,k}); non-negative by
    construction (clipped at 0), normalised by the caller."""
    score = 0.0
    for state, p in state_dist.items():
        m = (repair or {}).get(state)
        d = (damage or {}).get(state)
        if m is None or d is None:
            continue
        score += p * (m - eta * d)
    return max(0.0, score)


def repair_matrix_router(tasks, state_dist, repair_by_task, damage_by_task, eta=0.5):
    assert "test" not in repair_by_task, "test-set leakage into the router"
    raw = {t: repair_matrix_weights(state_dist, repair_by_task.get(t),
                                    damage_by_task.get(t), eta) for t in tasks}
    s = sum(raw.values())
    if s == 0:
        return uniform_router(tasks)      # Unknown-state fallback
    return {t: v / s for t, v in raw.items()}


def reverse_router(tasks, good_weights):
    """Matched-budget inverse assignment: send supervision where it helps
    LEAST (M5 falsification control)."""
    inv = {t: 1.0 - w for t, w in good_weights.items()}
    s = sum(inv.values())
    return {t: v / s for t, v in inv.items()}


def check_routing_invariants(weights):
    assert all(v >= 0 for v in weights.values()), "negative routing weight"
    assert abs(sum(weights.values()) - 1.0) < 1e-6, "weights not normalised"
    return True
