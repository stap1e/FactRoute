"""Routers (spec §14.2): Uniform / Random / Repair-matrix / Reverse.

Only the TRIVIAL routers exist now. The repair-matrix router's weight formula
is implemented as a pure function. The trainable/state-aware router is Phase-4
and NOT implemented (spec §22 prohibition; the H3 gate in
routing.repair_matrix must pass first).

Calibration-split guard (review MJ-09): v1 "asserted" `"test" not in
repair_by_task`, a dict keyed by TASK names — a vacuous check that no
test-split matrix could ever trip. Callers must now pass `calibration_split`
explicitly and it must be train or val. `rates_from_matrix` adapts the output
of repair_matrix() to the {state: value} layout the weights expect (v1's two
modules did not compose: TypeError).

Unknown-preserving: probability mass on a state that the matrix does not
cover is routed UNIFORMLY instead of being dropped (v1 skipped such states,
which quietly renormalised the evidence in favour of the measured ones).
"""
import random

CALIBRATION_SPLITS = ("train", "val")


def uniform_router(tasks):
    return {t: 1.0 / len(tasks) for t in tasks}


def random_router(tasks, seed=2026, minimum=0.05):
    rnd = random.Random(seed)
    w = [rnd.random() + minimum for _ in tasks]
    s = sum(w)
    return {t: x / s for t, x in zip(tasks, w)}


def rates_from_matrix(matrix, metric="net_repaired_fraction"):
    """repair_matrix() output {supervision: {state: cell}} -> {supervision:
    {state: value}}. States without the metric are omitted, never set to 0."""
    out = {}
    for sup, states in matrix.items():
        out[sup] = {st: cell[metric] for st, cell in states.items() if cell.get(metric) is not None}
    return out


def covered_mass(state_dist, repair, damage):
    """Probability mass of the states for which both a repair and a damage
    rate are available."""
    total_p = sum(float(p) for p in state_dist.values())
    if total_p <= 0:
        raise ValueError("state_dist has no probability mass")
    return sum(float(p) / total_p for s, p in state_dist.items()
               if (repair or {}).get(s) is not None and (damage or {}).get(s) is not None)


def repair_matrix_weights(state_dist, repair, damage, eta=0.5):
    """Σ_s p(s|i,f)·max(0, M_s − η D_s) over the states the matrix covers,
    with p normalised to sum 1. Returns a score in [0, covered_mass]; uncovered
    states add nothing here (the router routes their mass uniformly)."""
    total_p = sum(float(p) for p in state_dist.values())
    if total_p <= 0:
        raise ValueError("state_dist has no probability mass")
    score = 0.0
    for state, p in state_dist.items():
        m = (repair or {}).get(state)
        d = (damage or {}).get(state)
        if m is None or d is None:
            continue
        score += float(p) / total_p * max(0.0, float(m) - eta * float(d))
    return score


def repair_matrix_router(tasks, state_dist, repair_by_task, damage_by_task, eta=0.5, *,
                         calibration_split=None):
    """weights over `tasks` from per-state repair/damage rates.

    repair_by_task / damage_by_task: {task: {state: value}} (see rates_from_matrix).
    calibration_split: the split the matrix was measured on — required, and it
    must be a calibration split (train/val), never the test split.

    Unknown-preserving: for each task, the probability mass on states the
    matrix does not cover is routed uniformly: w_t ∝ score_t + (1 - covered_t)/K.
    """
    if calibration_split is None:
        raise AssertionError("state calibration_split explicitly: the routing weights may only "
                             "be estimated on a calibration split")
    if calibration_split not in CALIBRATION_SPLITS:
        raise AssertionError(f"routing weights estimated on split {calibration_split!r}: only "
                             f"{CALIBRATION_SPLITS} are calibration splits (test-set leakage)")
    if not tasks:
        raise ValueError("no tasks to route")
    raw = {}
    for t in tasks:
        covered = covered_mass(state_dist, repair_by_task.get(t), damage_by_task.get(t))
        raw[t] = repair_matrix_weights(state_dist, repair_by_task.get(t),
                                       damage_by_task.get(t), eta) + (1.0 - covered) / len(tasks)
    s = sum(raw.values())
    if s == 0:
        return uniform_router(tasks)      # every score clipped to 0: no evidence to route on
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
