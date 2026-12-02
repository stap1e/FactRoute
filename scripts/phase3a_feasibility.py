#!/usr/bin/env python3
"""Phase 3A — statistical feasibility of the H3 repair-matrix analysis on the
existing validation population (task I). Planning arithmetic on MEASURED
inputs (PILOT_ONLY): baseline error prevalence, per-observation prevalence,
initially correct / incorrect counts, patient clustering (ICC, design effect,
effective sample size), unknown-state proportions, and the facts-per-arm the
SESOI needs under sensitivity assumptions for the quantities one B1 pilot
cannot measure (cross-arm repair correlation, candidate-state support).

These are planning parameters, not evidence that H3 is true. The test split
is never read.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np  # noqa: E402

from factroute.utils.config import load_config, output_root, processed_dir, resolve_paths  # noqa: E402
from factroute.utils.provenance import run_identity, write_json  # noqa: E402
from factroute import constants as C  # noqa: E402
from factroute.data import label_semantics as LS  # noqa: E402
from factroute.data.manifests import load_manifest  # noqa: E402
from factroute.analysis import repair_matrix_analysis as RM  # noqa: E402

LABEL = "PILOT_ONLY"
SESOI = (0.05, 0.10, 0.20)
RHOS = (0.0, 0.3, 0.5, 0.7)
ALPHAS = {"familywise_0.05_single_contrast": 0.05, "familywise_0.05_bonferroni_4_contrasts": 0.0125}
POWERS = (0.8, 0.9)


def _records(eval_dir, label):
    p = os.path.join(eval_dir, label, "records.jsonl")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def fact_table(recs):
    """Definite facts scored under the correct image: correctness per fact."""
    out = {}
    for r in recs:
        if r["condition"] == "correct_image" and r["reference"] in ("YES", "NO"):
            out[(r["study_id"], r["observation"])] = {
                "study_id": r["study_id"], "patient_id": r["patient_id"], "observation": r["observation"],
                "reference": r["reference"], "answer": r["answer"], "ok": r["answer"] == r["reference"],
                "p_reference": r["probabilities"][r["candidates"].index(r["reference"])]}
    return out


def prevalence(rows, key="ok"):
    n = len(rows)
    k = sum(1 for r in rows if not r[key])
    lo, hi = RM.wilson(k, n) if n else (None, None)
    return {"n": n, "n_incorrect": k, "error_rate": round(k / n, 4) if n else None,
            "wilson95": [round(lo, 4), round(hi, 4)] if n else None,
            "n_patients": len({r["patient_id"] for r in rows})}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default="step0000")
    ap.add_argument("--pilot", default=None, help="label of the trained checkpoint (transition table)")
    ap.add_argument("--states", default=None, help="M3 candidate-state JSON (optional)")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--n-sims", type=int, default=40)
    args = ap.parse_args()
    cfg = resolve_paths(load_config("configs/datasets/mimic_cxr.yaml"))
    root = os.path.join(output_root(cfg), "phase3a")
    eval_dir = os.path.join(root, "eval")
    base = _records(eval_dir, args.baseline)
    if base is None:
        raise SystemExit(f"no baseline records for {args.baseline}")
    B = fact_table(base)
    rows = list(B.values())
    out = {"label": LABEL, "baseline_label": args.baseline, "pilot_label": args.pilot,
           "sesoi_repair_rate_difference": 0.10, "power_targets": list(POWERS),
           "alphas": ALPHAS, "pairing_rho_sensitivity": list(RHOS),
           **run_identity("configs/datasets/mimic_cxr.yaml", cfg, cfg["repo_root"])}

    # 1-3. prevalence, per observation, initially correct / incorrect
    out["baseline_error"] = prevalence(rows)
    out["baseline_error_by_observation"] = {o: prevalence([r for r in rows if r["observation"] == o])
                                            for o in C.CONDITIONS}
    out["baseline_error_by_reference"] = {ref: prevalence([r for r in rows if r["reference"] == ref])
                                          for ref in ("YES", "NO")}
    out["initially_correct"] = sum(r["ok"] for r in rows)
    out["initially_incorrect"] = sum(not r["ok"] for r in rows)

    # 4. unknown-state proportions from the label audit of the validation split
    val = load_manifest(processed_dir(cfg, "mimic_cxr"), "val")
    cells = {"total": 0, "positive": 0, "explicit_negative": 0, "uncertain": 0, "unknown": 0}
    for e in val:
        for lab in LS.labelled_cells(e):
            cells["total"] += 1
            cells[{"positive": "positive", "negative": "explicit_negative", "uncertain": "uncertain",
                   "unknown": "unknown"}[lab.polarity]] += 1
    out["label_states_all_val_cells"] = {**cells, "share": {k: round(cells[k] / cells["total"], 4)
                                                            for k in ("positive", "explicit_negative", "uncertain", "unknown")}}
    out["unknown_state"] = {
        "unknown_label_cells": cells["unknown"],
        "uncertain_referenced_facts_not_in_definite_population": cells["uncertain"],
        "uncertain_answers_on_definite_facts": sum(r["answer"] == "UNCERTAIN" for r in rows),
        "uncertain_answer_rate_on_definite_facts": round(sum(r["answer"] == "UNCERTAIN" for r in rows) / len(rows), 4),
        "candidate_failure_states": "NOT_MEASURED unless --states is given (the rule parser is unaudited)"}
    if args.states:
        st = json.load(open(args.states))
        agg = {}
        for o, b in st.get("states", {}).items():
            for k, v in (b.get("states") or {}).items():
                agg[k] = agg.get(k, 0) + v
        out["unknown_state"]["candidate_failure_states"] = {
            "source": os.path.basename(args.states), "counts_over_observations": agg,
            "note": "CANDIDATE types from two instruments (probe + direct answer); expression Unknown"}

    # 5. clustering of the baseline error over patients
    trecs = [{"study_id": r["study_id"], "patient_id": r["patient_id"], "observation": r["observation"],
              "state": "all", "arm": "B0", "before_ok": r["ok"], "after_ok": r["ok"]} for r in rows]
    icc = RM.intra_cluster_correlation(trecs, outcome="before_ok")
    out["patient_clustering_of_baseline_error"] = icc
    n_pat = len({r["patient_id"] for r in rows})
    m_cluster = len(rows) / n_pat            # population mean: the design effect applies to all facts
    icc_v = icc.get("icc") if icc.get("icc") is not None else 0.05
    deff_pop = 1 + (m_cluster - 1) * icc_v
    out["patient_clustering_of_baseline_error"].update({
        "n_patients": n_pat, "facts_per_patient_population_mean": round(m_cluster, 3),
        "design_effect_population": round(deff_pop, 4),
        "effective_sample_size_population": round(len(rows) / deff_pop, 1)})
    out["patient_clustering_note"] = (
        f"ICC estimated only over patients with >= 2 definite facts (mean cluster size there: "
        f"{icc.get('mean_cluster_size')}); the design effect used for power applies it to the "
        f"population mean of {m_cluster:.2f} facts per patient")

    # 6. pilot transition table (B0 -> B1 pilot), paired by fact
    repair_ref = None
    if args.pilot:
        P = _records(eval_dir, args.pilot)
        if P is not None:
            Pt = fact_table(P)
            common = [k for k in B if k in Pt]
            trans = [{"study_id": k[0], "patient_id": B[k]["patient_id"], "observation": k[1], "state": "all",
                      "arm": "B1_pilot", "before_ok": B[k]["ok"], "after_ok": Pt[k]["ok"]} for k in common]
            ana = RM.analyze(trans, ["B1_pilot"], states=["all"], eta=0.5, n_boot=args.n_boot)
            mat = RM.matrix(trans, ["B1_pilot"], states=["all"])
            out["pilot_transition"] = {
                "n_facts": len(trans), "n_patients": len({t["patient_id"] for t in trans}),
                "initially_wrong": int(sum(not t["before_ok"] for t in trans)),
                "initially_right": int(sum(t["before_ok"] for t in trans)),
                "repaired_of_initially_wrong": int(sum((not t["before_ok"]) and t["after_ok"] for t in trans)),
                "damaged_of_initially_right": int(sum(t["before_ok"] and not t["after_ok"] for t in trans)),
                "matrix": mat, "analysis": ana,
                "note": "PILOT_OBSERVED transitions of ONE seed on the validation population; not a method comparison"}
            rw = [t for t in trans if not t["before_ok"]]
            repair_ref = (sum(t["after_ok"] for t in rw) / len(rw)) if rw else None
            out["pilot_transition"]["repair_rate_initially_wrong"] = round(repair_ref, 4) if repair_ref is not None else None

    # 7. facts per arm the SESOI needs, with measured inputs and sensitivity for rho
    eta = out["baseline_error"]["error_rate"]
    ref_rate = repair_ref if repair_ref is not None else 0.3
    out["power_inputs"] = {"baseline_wrong_rate_measured": eta, "icc_measured": icc_v,
                           "mean_cluster_size": round(m_cluster, 3), "reference_arm_repair_rate": round(ref_rate, 4),
                           "reference_arm_repair_rate_source": "pilot transition" if repair_ref is not None else
                           "ASSUMED 0.3 (no pilot transition given)"}
    table = []
    for delta in SESOI:
        for rho in RHOS:
            for aname, alpha in ALPHAS.items():
                row = {"delta": delta, "rho": rho, "alpha": alpha, "alpha_name": aname}
                for pw in POWERS:
                    need = RM.facts_for_power(pw, eta, ref_rate, min(ref_rate + delta, 0.999), icc_v, m_cluster, rho, alpha)
                    row[f"facts_per_arm_power_{int(pw * 100)}"] = need
                    row[f"initially_wrong_power_{int(pw * 100)}"] = (int(round(need * eta)) if need else None)
                row["power_at_available_facts_80_target"] = RM.power_paired_cluster(
                    len(rows), eta, ref_rate, min(ref_rate + delta, 0.999), icc_v, m_cluster, rho,
                    alpha)["power"]
                table.append(row)
    out["facts_per_arm_required"] = table
    # supply: the validation population, and the per-observation supply
    out["supply"] = {"validation_definite_facts": len(rows), "validation_initially_wrong": out["initially_incorrect"],
                     "validation_patients": len({r["patient_id"] for r in rows}),
                     "per_observation": {o: {"definite": v["n"], "initially_wrong": v["n_incorrect"]}
                                         for o, v in out["baseline_error_by_observation"].items()},
                     "test_split": "NOT accessed (Phase 3A forbids it); the label audit counts 5,233 definite "
                                   "facts there — using them would need a separate authorisation"}
    verds = {}
    for rho in RHOS:
        need = [r for r in table if r["delta"] == 0.10 and r["rho"] == rho and r["alpha"] == 0.05][0]
        avail = out["initially_incorrect"]
        verds[str(rho)] = {"facts_per_arm_power_80": need["facts_per_arm_power_80"],
                           "initially_wrong_available": avail,
                           "feasible_with_validation_population": bool(need["facts_per_arm_power_80"] and need["facts_per_arm_power_80"] <= len(rows))}
    out["feasibility_sesoi_0.10_alpha_0.05"] = verds
    # simulation check with the measured ICC at the available sample size
    out["simulation_check"] = RM.simulate_power(len(rows), eta, ref_rate, min(ref_rate + 0.10, 0.999), icc_v,
                                                m_cluster, n_sims=args.n_sims, n_boot=200, seed=2026, alpha=0.05)
    out["distinctions"] = {
        "total_eligible_facts": len(rows), "initially_incorrect_facts": out["initially_incorrect"],
        "facts_within_candidate_failure_states": out["unknown_state"].get("candidate_failure_states"),
        "matched_observations_shared_across_arms": "every arm is scored on the SAME definite facts of the "
                                                    "validation population (fixed sheet); they are paired, never independent",
        "independent_patient_clusters": len({r["patient_id"] for r in rows})}
    out["fallback_rule"] = {
        "condition": "the validation population cannot support the state x supervision interaction analysis",
        "then": ["no M4 treatment-arm training", "no lowered minimum sample threshold", "no test-split access",
                 "no router"],
        "recommend_one_of": ["1. a separately authorised, patient-disjoint mechanism-evaluation cohort",
                             "2. a scientifically justified reduction of the failure-state taxonomy",
                             "3. an overall supervision-effect analysis without a selective-repair claim",
                             "4. prioritisation of H0 and H5 over the full routing method"]}
    write_json(os.path.join(root, "metrics", "h3_feasibility.json"), out)
    print(json.dumps({k: out[k] for k in ("baseline_error", "initially_correct", "initially_incorrect",
                                          "patient_clustering_of_baseline_error", "feasibility_sesoi_0.10_alpha_0.05")},
                     indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
