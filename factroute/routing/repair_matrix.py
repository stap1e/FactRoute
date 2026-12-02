"""Repair matrix counting (spec §13): RepairRate / DamageRate / NetRepair.

Pure counting over transition records — measurement, not routing. Routing
weights (§14.2) are Phase-4 and only valid if this matrix shows stable
differences (the H3 gate).

Gate statistics (review CR-08). v1 opened the gate when two REPAIR-RATE POINT
estimates differed by >= 0.05 with >= 20 initially-wrong facts per cell. Under
the null (every arm identical) that rule passed 100% of draws at n=20 and
92% at n=200. The gate now needs the raw transitions and:

  * uses NET repaired fraction, (fixed - broke) / n, per cell — damage is part
    of the quantity, with one denominator;
  * resamples STUDIES (a study's facts are never drawn independently);
  * takes the LARGEST per-state gap across supervision types (so comparing
    several states / arms cannot make passing easier);
  * opens only if the 95% bootstrap LOWER bound of that maximum is itself
    >= min_gap. Point estimates alone can never pass.
"""
from collections import defaultdict

import numpy as np

GATE_METRICS = ("net_repaired_fraction", "repair_rate")


def repair_matrix(transitions):
    """transitions: [{state, supervision, before_ok, after_ok}, ...]
    -> {supervision: {state: {repair_rate, damage_rate, net_repair,
    net_repaired_fraction, n_initially_wrong, n_initially_right}}}"""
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
            n = n_wrong + n_right
            rep = c["fixed"] / n_wrong if n_wrong else None
            dam = c["broke"] / n_right if n_right else None
            out[s][st] = {
                "repair_rate": round(rep, 4) if rep is not None else None,
                "damage_rate": round(dam, 4) if dam is not None else None,
                "net_repair": (round(rep - dam, 4)
                               if rep is not None and dam is not None else None),
                "net_repaired_fraction": round((c["fixed"] - c["broke"]) / n, 4) if n else None,
                "n_initially_wrong": n_wrong, "n_initially_right": n_right,
            }
    return out


def _cell_values(n, f, b, n_wrong, metric):
    safe = lambda x: np.where(x > 0, x, 1)                 # noqa: E731
    if metric == "net_repaired_fraction":
        return (f - b) / safe(n), n >= 1
    if metric == "repair_rate":
        return np.where(n_wrong > 0, f / safe(n_wrong), 0.0), n_wrong
    raise ValueError(f"unknown gate metric {metric!r}; choose from {GATE_METRICS}")


def _gaps(values, eligible, min_n, n_states):
    """Per state: max - min among supervision cells with >= min_n units."""
    out = {}
    for i in range(n_states):
        v = values[i][eligible[i] >= min_n]
        out[i] = float(v.max() - v.min()) if v.size >= 2 else None
    return out


def matrix_has_stable_differences(matrix=None, min_gap=0.05, transitions=None,
                                  n_boot=2000, seed=2026, alpha=0.05,
                                  metric="net_repaired_fraction", *, smoke_min_n=None):
    """H3 gate at SMOKE scale: does some supervision type beat another by `min_gap`
    on some state, with study-clustered evidence?

    NOT the scientific gate. `smoke_min_n` is a smoke threshold that must be
    stated by the caller (there is deliberately no default: 20 observations is
    not a scientific sample size); the formal gate is
    analysis.repair_matrix_analysis.formal_gate, which also needs patients per
    cell, several seeds and a stated power-based sample size.

    `transitions` are the raw records [{study_id, state, supervision,
    before_ok, after_ok}] measured on the CALIBRATION split; they are required
    for a pass. `matrix` (a repair_matrix() dict) is only used to report the
    point-estimate gaps when no transitions are given.
    """
    if smoke_min_n is None:
        raise ValueError("state smoke_min_n explicitly (a smoke threshold, never a scientific "
                         "sample size); the formal gate is analysis.repair_matrix_analysis."
                         "formal_gate")
    min_n = int(smoke_min_n)
    if metric not in GATE_METRICS:
        raise ValueError(f"unknown gate metric {metric!r}; choose from {GATE_METRICS}")
    base = {"metric": metric, "min_gap": min_gap, "min_n": min_n, "cluster": "study"}
    if not transitions:
        point_gaps = {}
        if matrix:
            for st in sorted({s for sup in matrix.values() for s in sup}):
                vals = [sup[st][metric] for sup in matrix.values()
                        if st in sup and sup[st].get(metric) is not None]
                point_gaps[st] = round(max(vals) - min(vals), 4) if len(vals) >= 2 else None
        return base | {"passes": False, "point_gaps": point_gaps, "max_gap_point": None,
                       "ci95_low": None,
                       "reason": "no transitions given: point estimates are not evidence; "
                                 "pass the per-study records for the cluster bootstrap"}
    states = sorted({t["state"] for t in transitions})
    sups = sorted({t["supervision"] for t in transitions})
    studies = sorted({t["study_id"] for t in transitions})
    if "test" in {t.get("split", "") for t in transitions}:
        raise AssertionError("the H3 gate must be computed on the calibration split, "
                             "never on transitions measured on the test split")
    s_idx = np.array([studies.index(t["study_id"]) for t in transitions])
    cell = np.array([states.index(t["state"]) * len(sups) + sups.index(t["supervision"])
                     for t in transitions])
    before = np.array([bool(t["before_ok"]) for t in transitions])
    after = np.array([bool(t["after_ok"]) for t in transitions])
    fixed, broke, wrong = (~before) & after, before & (~after), ~before
    ncell, S = len(states) * len(sups), len(studies)

    def gaps_for(w):
        n = np.bincount(cell, weights=w, minlength=ncell)
        f = np.bincount(cell, weights=w * fixed, minlength=ncell)
        b = np.bincount(cell, weights=w * broke, minlength=ncell)
        nw = np.bincount(cell, weights=w * wrong, minlength=ncell)
        values, units = _cell_values(n, f, b, nw, metric)
        return _gaps(values.reshape(len(states), len(sups)), units.reshape(len(states), len(sups)),
                     min_n, len(states))

    point = gaps_for(np.ones(len(transitions)))
    point_gaps = {states[i]: (None if g is None else round(g, 4)) for i, g in point.items()}
    finite = [g for g in point.values() if g is not None]
    point_max = max(finite) if finite else None
    rng = np.random.default_rng(seed)
    boot = np.full(int(n_boot), np.nan)
    for k in range(int(n_boot)):
        mult = np.bincount(rng.integers(0, S, S), minlength=S)
        g = gaps_for(mult[s_idx])
        vals = [x for x in g.values() if x is not None]
        boot[k] = max(vals) if vals else np.nan
    ok = boot[~np.isnan(boot)]
    if ok.size == 0:
        return base | {"passes": False, "point_gaps": point_gaps, "max_gap_point": point_max,
                       "ci95_low": None, "ci95_high": None, "n_boot": int(n_boot),
                       "n_studies": S, "n_transitions": len(transitions),
                       "reason": "no state has two supervision cells with the minimum sample"}
    lo = float(np.percentile(ok, 100 * alpha / 2))
    hi = float(np.percentile(ok, 100 * (1 - alpha / 2)))
    return base | {
        "passes": bool(point_max is not None and lo >= min_gap),
        "point_gaps": point_gaps, "max_gap_point": None if point_max is None else round(point_max, 4),
        "ci95_low": round(lo, 4), "ci95_high": round(hi, 4), "alpha": alpha,
        "n_boot": int(n_boot), "n_boot_valid": int(ok.size), "seed": seed,
        "n_studies": S, "n_transitions": len(transitions),
    }
