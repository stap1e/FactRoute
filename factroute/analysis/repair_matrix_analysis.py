"""M4 repair-matrix analysis and the FORMAL H3 gate (task I).

A transition record is one (study, observation) under one supervision arm,
measured from ONE shared starting checkpoint:

    {study_id, patient_id, observation, arm, state, before_ok, after_ok,
     state_probability (optional), seed (optional)}

Definitions (all over eligible facts with a reliable label):
    repair   R(s,a) = P(correct_after | wrong_before, state = s, arm = a)
    damage   D(s,a) = P(wrong_after   | right_before, state = s, arm = a)
              on the SEPARATE initially-correct population, never on the wrong one
    utility  U(s,a) = R(s,a) - eta * D(s,a)
    net      (wrong->correct - correct->wrong) / eligible facts of the cell

Statistics: paired PATIENT-clustered bootstrap (a patient's facts are never
drawn independently; study clusters when no patient id exists) — every draw
resamples clusters once and weights all comparisons with the same multiplicities,
so the arms stay paired on the same facts; Wilson intervals per rate; effective
sample size from the intra-cluster correlation; Holm-corrected pairwise tests
next to a simultaneous paired PERMUTION test (arm labels permuted within each
cluster); soft re-weighting for
candidate-state uncertainty.

The gate (task document §15): the old smoke threshold (`min_n = 20` in
routing.repair_matrix) is NOT a scientific sample-size requirement. The formal
gate takes explicit minimum facts and patients per cell and a minimum number of
seeds, and opens only when the patient-clustered 95 % LOWER bound of the
utility gap between two arms reaches `min_gap` in some state; otherwise it
reports INSUFFICIENT_SAMPLE or NO_STABLE_DIFFERENCE — never a pass on a point
estimate.
"""
from collections import defaultdict
from math import sqrt
from statistics import NormalDist

import numpy as np

EPS = 1e-12


# ------------------------------------------------------------- validation
def check_common_pretreatment(records, arms):
    """Every arm must see the same facts with the same pre-treatment state and
    outcome: the state assignment is fixed once, on the shared checkpoint."""
    arms = list(arms)
    seen, arms_of = {}, defaultdict(set)
    for r in records:
        if r["arm"] not in arms:
            raise ValueError(f"arm {r['arm']!r} is not in the comparison {arms}")
        key = (r["study_id"], r["observation"], r.get("seed"))
        sig = (bool(r["before_ok"]), r["state"])
        if key in seen and seen[key] != sig:
            raise ValueError(f"{key}: pre-treatment state/outcome differs between arms "
                             f"({seen[key]} vs {sig}); states must be fixed on one checkpoint")
        seen[key] = sig
        arms_of[key].add(r["arm"])
    partial = [k for k, v in arms_of.items() if v != set(arms)]
    if partial:
        raise ValueError(f"{len(partial)} facts are not measured under every arm")
    return True


# ----------------------------------------------------------- column tables
def _cluster_of(r):
    return r.get("patient_id") or r["study_id"]


def _pack(records):
    """Column arrays of the transition records (fast weighted cell counts)."""
    clusters = sorted({_cluster_of(r) for r in records})
    cid = {c: i for i, c in enumerate(clusters)}
    return {"n": len(records), "cluster_id": np.array([cid[_cluster_of(r)] for r in records], dtype=int),
            "n_clusters": len(clusters),
            "arm": np.array([r["arm"] for r in records]),
            "state": np.array([r["state"] for r in records]),
            "patient": np.array([r.get("patient_id") or r["study_id"] for r in records]),
            "before": np.array([bool(r["before_ok"]) for r in records], dtype=bool),
            "after": np.array([bool(r["after_ok"]) for r in records], dtype=bool),
            "soft": np.array([float(r.get("state_probability", 1.0)) for r in records])}


def _draw_weights(t, rng):
    """Patient-clustered resample: multiplicity of every record in one draw."""
    counts = np.bincount(rng.integers(0, t["n_clusters"], t["n_clusters"]), minlength=t["n_clusters"])
    return counts[t["cluster_id"]].astype(float)


def _cell(t, arm, state, weights, use_soft=False):
    m = (t["arm"] == arm) & (t["state"] == state)
    base = weights[m] * (t["soft"][m] if use_soft else 1.0)
    before, after = t["before"][m], t["after"][m]
    wrong, right = ~before, before
    return {"n": int(m.sum()), "n_wrong": float(base[wrong].sum()), "n_right": float(base[right].sum()),
            "fixed": float(base[wrong & after].sum()), "broke": float(base[right & ~after].sum()),
            "n_patients": int(len(set(t["patient"][m].tolist())))}


def wilson(k, n, z=1.96):
    if n <= EPS:
        return (None, None)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4))


def _rates(c):
    repair = c["fixed"] / c["n_wrong"] if c["n_wrong"] > EPS else None
    damage = c["broke"] / c["n_right"] if c["n_right"] > EPS else None
    total = c["n_wrong"] + c["n_right"]
    return {"n_facts": c["n"], "n_patients": c["n_patients"],
            "n_initially_wrong": round(c["n_wrong"], 2), "n_initially_right": round(c["n_right"], 2),
            "repair_rate": round(repair, 4) if repair is not None else None,
            "repair_ci95": list(wilson(c["fixed"], c["n_wrong"])) if repair is not None else None,
            "damage_rate": round(damage, 4) if damage is not None else None,
            "damage_ci95": list(wilson(c["broke"], c["n_right"])) if damage is not None else None,
            "net_repaired_fraction": round((c["fixed"] - c["broke"]) / total, 4) if total > EPS else None}


def cell_counts(records, arm, state, soft=False):
    """(Unweighted) counts of a (arm, state) cell."""
    t = _pack([r for r in records if r["arm"] == arm and r["state"] == state])
    return _cell(t, arm, state, np.ones(t["n"]), use_soft=soft)


def _metric(c, metric, eta):
    rates = _rates(c)
    if metric == "utility":
        return (rates["repair_rate"] - eta * rates["damage_rate"]
                if rates["repair_rate"] is not None and rates["damage_rate"] is not None else None)
    return rates[metric]


def matrix(records, arms, states=None, eta=0.5, soft=False):
    """{arm: {state: rates + utility}} of the whole table."""
    t = _pack(records)
    states = states or sorted(set(t["state"].tolist()))
    w = np.ones(t["n"])
    out = {}
    for arm in arms:
        out[arm] = {}
        for st in states:
            rates = _rates(_cell(t, arm, st, w, use_soft=soft))
            r, d = rates["repair_rate"], rates["damage_rate"]
            rates["utility"] = round(r - eta * d, 4) if r is not None and d is not None else None
            out[arm][st] = rates
    return out


# ---------------------------------------------------- clustering quantities
def intra_cluster_correlation(records, outcome="after_ok"):
    """One-way random-effects ICC of a binary outcome over the clusters (ANOVA-style
    decomposition; negative estimates are reported as 0) and the design effect."""
    t = _pack(records)
    y = t["after"].astype(float) if outcome == "after_ok" else (~t["before"]).astype(float)
    groups = [y[t["cluster_id"] == c] for c in range(t["n_clusters"])]
    multi = [g for g in groups if len(g) >= 2]
    if len(multi) < 2:
        return {"icc": None, "n_clusters": t["n_clusters"], "mean_cluster_size": None,
                "design_effect": None, "effective_sample_size": None,
                "note": "the ICC needs at least two clusters with two facts"}
    n_i = np.array([len(g) for g in multi], dtype=float)
    means = np.array([g.mean() for g in multi])
    k = len(multi)
    grand = y.mean()
    n0 = (n_i.sum() - (n_i ** 2).sum() / n_i.sum()) / (k - 1)
    msb = float((n_i * (means - grand) ** 2).sum() / (k - 1))
    msw = float(sum(((g - m) ** 2).sum() for g, m in zip(multi, means)) / (n_i.sum() - k))
    rho = (msb - msw) / (msb + (n0 - 1) * msw) if (msb + (n0 - 1) * msw) > EPS else 0.0
    rho = max(float(rho), 0.0)
    m = float(n_i.sum() / k)
    deff = 1 + (m - 1) * rho
    return {"icc": round(rho, 4), "n_clusters": t["n_clusters"], "mean_cluster_size": round(m, 3),
            "design_effect": round(deff, 4), "effective_sample_size": round(float(n_i.sum() / deff), 1)}


# --------------------------------------------------- paired clustered bootstrap
def paired_gap_bootstrap(records, arm_a, arm_b, state, metric="repair_rate", n_boot=2000,
                         seed=2026, eta=0.5):
    """Paired, patient-clustered bootstrap of (arm_a - arm_b) in one state.

    metric: repair_rate | damage_rate | utility | net_repaired_fraction. A
    patient-clustered resample never splits a patient's facts, and both arms
    are scored on the same resampled facts (they share the fact set).
    """
    rows = [r for r in records if r["state"] == state and r["arm"] in (arm_a, arm_b)]
    if not rows:
        return {"n": 0, "status": "NO_DATA"}
    t = _pack(rows)
    ones = np.ones(t["n"])

    def gap(w):
        ga, gb = (_metric(_cell(t, arm_a, state, w), metric, eta),
                  _metric(_cell(t, arm_b, state, w), metric, eta))
        return None if ga is None or gb is None else ga - gb

    point = gap(ones)
    rng = np.random.default_rng(int(seed))
    draws = np.array([g for g in (gap(_draw_weights(t, rng)) for _ in range(int(n_boot)))
                      if g is not None])
    if draws.size == 0:
        return {"n": t["n"], "status": "UNDEFINED", "reason": "a cell is empty in every draw"}
    lo, hi = float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))
    p = 2 * min((draws <= 0).mean(), (draws >= 0).mean())
    return {"n": t["n"], "n_clusters": t["n_clusters"], "status": "OK", "metric": metric,
            "point": round(float(point), 4) if point is not None else None,
            "ci95": [round(lo, 4), round(hi, 4)], "p_two_sided": round(float(min(1.0, p)), 4),
            "n_boot_valid": int(draws.size),
            "cluster": "patient" if rows[0].get("patient_id") else "study"}


def holm(pvalues):
    """Holm-Bonferroni adjusted p-values ({name: adjusted})."""
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m, out, running = len(items), {}, 0.0
    for i, (name, p) in enumerate(items):
        running = max(running, (m - i) * p)
        out[name] = round(float(min(1.0, running)), 4)
    return out


def simultaneous_permutation_test(records, arms, states, metric="utility", n_perm=1000, seed=2026,
                                  eta=0.5):
    """One test for ALL comparisons at once (multiplicity without independence
    assumptions): a paired PERMUTATION null.

    In every draw the arm labels are permuted at random INSIDE each cluster, so
    the facts stay paired, a patient's facts keep their dependence, and under
    the null of no arm difference the labels are exchangeable. The statistic is
    the largest |gap| over all arm pairs and states; p = share of draws whose
    maximum reaches the observed one. (A plain bootstrap of the maximum is
    centred on the observed value and tests nothing.)
    """
    arms = list(arms)
    t = _pack(records)
    arm_idx = np.array([arms.index(a) for a in t["arm"].tolist()])
    k = len(arms)
    pairs = [(a, b) for i, a in enumerate(arms) for b in arms[i + 1:]]
    ones = np.ones(t["n"])

    def max_gap(tab):
        best = 0.0
        for a, b in pairs:
            for st in states:
                ga = _metric(_cell(tab, a, st, ones), metric, eta)
                gb = _metric(_cell(tab, b, st, ones), metric, eta)
                if ga is not None and gb is not None:
                    best = max(best, abs(ga - gb))
        return best

    observed = max_gap(t)
    rng = np.random.default_rng(int(seed))
    null = []
    for _ in range(int(n_perm)):
        perm = np.argsort(rng.random((t["n_clusters"], k)), axis=1)      # one permutation per cluster
        shuffled = np.array(arms)[perm[t["cluster_id"], arm_idx]]
        null.append(max_gap({**t, "arm": shuffled}))
    null = np.array(null)
    return {"observed_max_gap": round(float(observed), 4), "n_perm": int(n_perm),
            "p_simultaneous": round(float((null >= observed - 1e-12).mean()), 4),
            "null_max_gap_ci95": [round(float(np.percentile(null, 2.5)), 4),
                                  round(float(np.percentile(null, 97.5)), 4)],
            "note": "paired permutation: arm labels permuted within each cluster; max |gap| "
                    "over all arm pairs x states"}


# ------------------------------------------------------------------ analysis
def analyze(records, arms, states=None, eta=0.5, n_boot=2000, seed=2026, soft=False):
    """Full repair-matrix analysis of one seed."""
    arms = list(arms)
    check_common_pretreatment(records, arms)
    t = _pack(records)
    states = states or sorted(set(t["state"].tolist()))
    out = {"arms": arms, "states": states, "eta": eta, "matrix": matrix(records, arms, states, eta),
           "matrix_soft_states": matrix(records, arms, states, eta, soft=True) if soft else None,
           "clustering": intra_cluster_correlation(records),
           "class_balance": {"n_facts": len(records), "n_patients": t["n_clusters"],
                             "initially_wrong": int((~t["before"]).sum()),
                             "initially_right": int(t["before"].sum()),
                             "by_state": {s: int((t["state"] == s).sum() / len(arms))
                                          for s in states}},
           "comparisons": {}}
    raw_p = {}
    for i, a in enumerate(arms):
        for b in arms[i + 1:]:
            for st in states:
                for metric in ("repair_rate", "damage_rate", "utility"):
                    key = f"{a}|{b}|{st}|{metric}"
                    res = paired_gap_bootstrap(records, a, b, st, metric=metric, n_boot=n_boot,
                                               seed=seed, eta=eta)
                    out["comparisons"][key] = res
                    if res.get("status") == "OK" and res["point"] is not None:
                        raw_p[key] = res["p_two_sided"]
    out["holm_adjusted_p"] = holm(raw_p) if raw_p else {}
    out["simultaneous"] = simultaneous_permutation_test(records, arms, states,
                                                         n_perm=min(n_boot, 1000), seed=seed, eta=eta)
    out["state_by_arm_interaction"] = _interaction(records, arms, states, eta)
    out["recommendation"] = recommend(out)
    return out


def _interaction(records, arms, states, eta):
    """A state-by-arm interaction shows as an arm RANKING that changes with the state."""
    mat = matrix(records, arms, states, eta=eta)
    rankings = {st: sorted(arms, key=lambda a: -(mat[a][st]["utility"] if mat[a][st]["utility"]
                                                  is not None else -1.0)) for st in states}
    complete = [st for st in states if all(mat[a][st]["utility"] is not None for a in arms)]
    return {"utility_ranking_by_state": rankings,
            "ranking_identical_across_states": (len({tuple(rankings[s]) for s in complete}) <= 1
                                                if complete else None),
            "states_with_all_arms": complete}


def recommend(analysis):
    """'single_arm_dominates' only when one arm beats every other in EVERY state
    with Holm-adjusted paired tests below 0.05 — then the simpler fixed method
    is the recommendation. Anything else is reported as what it is."""
    arms, states = analysis["arms"], analysis["states"]
    holm_p, mat = analysis.get("holm_adjusted_p", {}), analysis["matrix"]
    if not states or len(arms) < 2:
        return {"verdict": "NO_DATA"}

    def u(a, st):
        return mat[a][st]["utility"]

    def better(a, b, st):
        return u(a, st) is not None and (u(b, st) is None or u(a, st) > u(b, st))

    dominators = None
    for st in states:
        if not all(u(a, st) is not None for a in arms):
            continue
        top = {a for a in arms if all(better(a, b, st) for b in arms if b != a)}
        dominators = top if dominators is None else dominators & top
    if dominators and len(dominators) == 1:
        a = next(iter(dominators))
        significant = all(holm_p.get(f"{a}|{b}|{st}|utility", 1.0) < 0.05
                          for st in states for b in arms if b != a)
        if significant:
            return {"verdict": "single_arm_dominates", "arm": a,
                    "recommendation": "use the simpler fixed supervision: no state-by-arm "
                                      "interaction supports routing"}
        return {"verdict": "one_arm_best_but_not_significant", "arm": a,
                "note": "one arm ranks first everywhere; the Holm-adjusted tests do not "
                        "separate it from the others"}
    if analysis.get("state_by_arm_interaction", {}).get("ranking_identical_across_states"):
        return {"verdict": "no_state_interaction",
                "note": "arm ranking identical across states and no arm separates from the rest"}
    return {"verdict": "state_dependent_or_inconclusive",
            "note": "the arm ranking changes with the state; read the Holm-adjusted tests and "
                    "the formal gate before any routing claim"}


# --------------------------------------------------------------------- gate
def formal_gate(analysis, min_gap, min_facts_per_cell, min_patients_per_cell, min_seeds,
                seeds_analysed=1):
    """The scientific H3 gate (task document §15). No sample size has a default:
    the caller states one (a power analysis should set it).

    PASS needs: every state x arm cell with at least `min_facts_per_cell` facts
    and `min_patients_per_cell` patients, at least `min_seeds` seeds analysed,
    and in some state the patient-clustered 95 % LOWER bound of the utility gap
    between two arms >= min_gap.
    """
    for name, v in (("min_gap", min_gap), ("min_facts_per_cell", min_facts_per_cell),
                    ("min_patients_per_cell", min_patients_per_cell), ("min_seeds", min_seeds)):
        if v is None:
            raise ValueError(f"{name} must be stated explicitly: the gate has no default "
                             "sample size")
    thin = [f"{a}|{st}: {c['n_facts']} facts / {c['n_patients']} patients"
            for a, states in analysis["matrix"].items() for st, c in states.items()
            if c["n_facts"] < min_facts_per_cell or c["n_patients"] < min_patients_per_cell]
    best = None
    for key, res in analysis["comparisons"].items():
        if key.endswith("|utility") and res.get("status") == "OK" and res.get("ci95"):
            if best is None or res["ci95"][0] > best["ci95_low"]:
                best = {"comparison": key, "ci95_low": res["ci95"][0]}
    reasons = []
    if seeds_analysed < min_seeds:
        reasons.append(f"seeds analysed {seeds_analysed} < {min_seeds}")
    if thin:
        reasons.append(f"{len(thin)} cells below the minimum sample (e.g. {thin[:4]})")
    if best is None or best["ci95_low"] < min_gap:
        reasons.append("no state has a utility gap whose clustered 95% lower bound reaches "
                       f"{min_gap}" + (f" (best lower bound {best['ci95_low']} in "
                                       f"{best['comparison']})" if best else ""))
    if seeds_analysed < min_seeds or thin:
        verdict = "INSUFFICIENT_SAMPLE"
    else:
        verdict = "NO_STABLE_DIFFERENCE" if reasons else "PASS"
    return {"verdict": verdict, "min_gap": min_gap, "min_facts_per_cell": min_facts_per_cell,
            "min_patients_per_cell": min_patients_per_cell, "min_seeds": min_seeds,
            "seeds_analysed": seeds_analysed, "best_utility_gap": best, "reasons": reasons}


# --------------------------------------------------------------------- power
def power_paired_cluster(n_facts, baseline_wrong_rate, repair_a, repair_b, icc=0.05,
                         mean_cluster_size=4.0, pairing_rho=0.5, alpha=0.05):
    """Analytic power for a paired difference in REPAIR rates between two arms.

    Accounts for the baseline error prevalence (only initially wrong facts carry
    repair information), clustering (design effect from the ICC) and the pairing
    of both arms on the same facts (pairing_rho: correlation of the two outcomes
    on a fact; 0 = independent samples). A planning approximation, not a
    validated sample size.
    """
    nd = NormalDist()
    n_wrong = n_facts * baseline_wrong_rate
    deff = 1 + (mean_cluster_size - 1) * max(icc, 0.0)
    n_eff = n_wrong / deff
    p_bar = (repair_a + repair_b) / 2
    var = 2 * p_bar * (1 - p_bar) * (1 - pairing_rho)
    delta = abs(repair_a - repair_b)
    se = sqrt(var / n_eff) if n_eff > 0 and var > 0 else float("inf")
    power = nd.cdf(delta / se - nd.inv_cdf(1 - alpha / 2)) if se not in (0.0, float("inf")) else 0.0
    return {"n_facts_per_arm": n_facts, "n_initially_wrong": n_wrong,
            "design_effect": round(deff, 4), "effective_n_wrong": round(n_eff, 1),
            "delta_repair": round(delta, 4), "power": round(power, 4),
            "facts_per_arm_for_80pct": facts_for_power(0.8, baseline_wrong_rate, repair_a, repair_b,
                                                       icc, mean_cluster_size, pairing_rho, alpha)}


def facts_for_power(target, baseline_wrong_rate, repair_a, repair_b, icc=0.05, mean_cluster_size=4.0,
                    pairing_rho=0.5, alpha=0.05):
    """Facts per arm needed for `target` power under the analytic approximation."""
    nd = NormalDist()
    p_bar = (repair_a + repair_b) / 2
    var = 2 * p_bar * (1 - p_bar) * (1 - pairing_rho)
    deff = 1 + (mean_cluster_size - 1) * max(icc, 0.0)
    delta = abs(repair_a - repair_b)
    if delta <= 0 or baseline_wrong_rate <= 0:
        return None
    n_eff = var * (nd.inv_cdf(1 - alpha / 2) + nd.inv_cdf(target)) ** 2 / delta ** 2
    return int(np.ceil(n_eff * deff / baseline_wrong_rate))


def power_table(deltas=(0.05, 0.10, 0.20), ns=(500, 1000, 2000, 4000, 8000),
                baseline_wrong_rate=0.3, repair_a=0.3, **kw):
    """Planning reference: power for each (facts per arm, detectable repair gap)."""
    return [{"n_facts_per_arm": n, "delta_repair": d,
             **power_paired_cluster(n, baseline_wrong_rate, repair_a, repair_a + d, **kw)}
            for d in deltas for n in ns]


def simulate_power(n_facts, baseline_wrong_rate, repair_a, repair_b, icc=0.05, mean_cluster_size=4.0,
                   n_sims=40, n_boot=200, seed=2026, alpha=0.05, state="s"):
    """Simulation check of the analytic power: a latent patient effect gives the
    ICC, a shared fact effect gives the pairing, and the paired clustered
    bootstrap test runs on every simulated data set."""
    rng = np.random.default_rng(int(seed))
    sigma_u = sqrt(3.0 * max(icc, 0.0) / max(1 - max(icc, 0.0), EPS))   # logistic residual var ~ 3
    rejected = 0
    for s in range(int(n_sims)):
        recs = []
        n_pat = max(2, int(round(n_facts / mean_cluster_size)))
        for p in range(n_pat):
            u = rng.normal(0, sigma_u)
            for k in range(int(round(mean_cluster_size))):
                wrong = rng.random() < baseline_wrong_rate
                v = rng.normal(0, 1)
                fact = {"study_id": f"st{p}_{k}", "patient_id": f"p{p}", "observation": "o",
                        "state": state, "seed": s}
                for arm, rate in (("A", repair_a), ("B", repair_b)):
                    after = wrong and (np.log(rate / (1 - rate)) + u + v + rng.logistic() > 0)
                    recs.append({**fact, "arm": arm, "before_ok": not wrong, "after_ok": bool(after)})
        res = paired_gap_bootstrap(recs, "A", "B", state, metric="repair_rate", n_boot=n_boot,
                                   seed=int(rng.integers(1 << 30)))
        rejected += int(res.get("status") == "OK" and res["p_two_sided"] < alpha)
    return {"n_facts_per_arm": n_facts, "delta_repair": round(abs(repair_a - repair_b), 4),
            "n_sims": int(n_sims), "simulated_power": round(rejected / int(n_sims), 4),
            "analytic_power_independent": power_paired_cluster(
                n_facts, baseline_wrong_rate, repair_a, repair_b, icc, mean_cluster_size,
                pairing_rho=0.0)["power"]}


__all__ = ["check_common_pretreatment", "wilson", "cell_counts", "matrix",
           "intra_cluster_correlation", "paired_gap_bootstrap", "holm",
           "simultaneous_permutation_test", "analyze", "recommend", "formal_gate",
           "power_paired_cluster", "facts_for_power", "power_table", "simulate_power"]
