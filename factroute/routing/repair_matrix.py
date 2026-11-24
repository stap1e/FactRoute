"""Repair matrix counting (spec §13): RepairRate / DamageRate / NetRepair.

Pure counting over transition records — measurement, not routing. Routing
weights (§14.2) are Phase-4 and only valid if this matrix shows stable
differences (the H3 gate).
"""
from collections import defaultdict


def repair_matrix(transitions):
    """transitions: [{state, supervision, before_ok, after_ok}, ...]
    -> {supervision: {state: {repair_rate, damage_rate, net_repair, n}}}"""
    agg = defaultdict(lambda: defaultdict(lambda: {"fixed": 0, "broke": 0,
                                                   "n_wrong": 0, "n_right": 0}))
    for t in transitions:
        cell = agg[t["supervision"]][t["state"]]
        if t["before_ok"]:
            cell["n_right"] += 1
            if not t["after_ok"]:
                cell["broke"] += 1
        else:
            cell["n_wrong"] += 1
            if t["after_ok"]:
                cell["fixed"] += 1
    out = {}
    for s, states in agg.items():
        out[s] = {}
        for st, c in states.items():
            n_wrong, n_right = c["n_wrong"], c["n_right"]
            rep = c["fixed"] / n_wrong if n_wrong else None
            dam = c["broke"] / n_right if n_right else None
            out[s][st] = {
                "repair_rate": round(rep, 4) if rep is not None else None,
                "damage_rate": round(dam, 4) if dam is not None else None,
                "net_repair": (round(rep - dam, 4)
                               if rep is not None and dam is not None else None),
                "n_initially_wrong": n_wrong, "n_initially_right": n_right,
            }
    return out


def matrix_has_stable_differences(matrix, min_gap=0.05, min_n=20):
    """H3 gate: does any supervision type beat another by min_gap on any
    state with enough samples? Honest boolean — no forcing."""
    per_state = defaultdict(dict)
    for sup, states in matrix.items():
        for st, v in states.items():
            if v["repair_rate"] is not None and v["n_initially_wrong"] >= min_n:
                per_state[st][sup] = v["repair_rate"]
    gaps = {}
    for st, by_sup in per_state.items():
        if len(by_sup) >= 2:
            vals = sorted(by_sup.items(), key=lambda kv: -kv[1])
            gap = vals[0][1] - vals[-1][1]
            gaps[st] = round(gap, 4)
    return {"passes": any(g >= min_gap for g in gaps.values()),
            "gaps": gaps, "min_gap": min_gap, "min_n": min_n}
