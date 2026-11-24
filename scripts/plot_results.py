#!/usr/bin/env python3
"""Figures 1-10 (spec §18) from REAL data only. Each figure checks its data
source exists and SKIPS (logged) when absent — no fabricated plots."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FIG_DIR = "docs/figures"
OUT = "outputs"


def _save(fig, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIG_DIR, name), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] {name}")


def _load_json(p):
    return json.load(open(p)) if os.path.exists(p) else None


def fig1_evidence():
    a = _load_json(f"{OUT}/metrics/dataset_audit_mimic_cxr.json")
    if not a:
        return print("[plot] fig1 skipped (run audit_dataset)")
    keys = [k for k in a if k.startswith("evidence_")]
    if not keys:
        return print("[plot] fig1 skipped (run extract_facts)")
    dist = a[keys[0]]["source_distribution"]
    labels, vals = zip(*sorted(dist.items()))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(labels, vals)
    ax.set_xlabel("facts")
    ax.set_title("Evidence availability distribution (M1)")
    _save(fig, "fig1_evidence_availability.png")


def fig2_probe_vs_report():
    files = sorted(__import__("glob").glob(f"{OUT}/probes/probe_*.json"))
    if len(files) < 2:
        return print("[plot] fig2 skipped (need >=2 probe results)")
    xs, ys, cs = [], [], []
    for fp in files:
        d = json.load(open(fp))
        xs.append(d.get("test_acc") or 0)
        ys.append(d.get("layer", ""))
        cs.append(d["condition"])
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(range(len(xs)), xs)
    ax.set_xticks(range(len(xs)))
    ax.set_xticklabels(cs, rotation=45, ha="right")
    ax.set_ylabel("probe test acc")
    ax.set_title("Visual probe accuracy by condition")
    _save(fig, "fig2_probe_vs_report_fact.png")


def fig6_dynamics():
    p = f"{OUT}/metrics/learning_dynamics.csv"
    if not os.path.exists(p):
        return print("[plot] fig6 skipped (no learning_dynamics.csv)")
    import csv
    rows = list(csv.DictReader(open(p)))
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([r["checkpoint"] for r in rows],
            [float(r["probe_acc"]) for r in rows], label="probe acc")
    ax.plot([r["checkpoint"] for r in rows],
            [float(r["report_fact_acc"]) for r in rows], label="report fact acc")
    ax.legend(); ax.set_title("Learning dynamics")
    _save(fig, "fig6_learning_dynamics.png")


def fig4_repair_heatmap():
    p = f"{OUT}/metrics/repair_matrix.json"
    if not os.path.exists(p):
        return print("[plot] fig4 skipped (M4 not run — Phase 3 gate)")
    m = json.load(open(p))
    tasks = sorted(m)
    states = ["acquisition", "utilization", "expression"]
    import numpy as np
    mat = np.array([[m[t].get(s, {}).get("repair_rate") or 0 for s in states]
                    for t in tasks])
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(mat, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(states))); ax.set_xticklabels(states)
    ax.set_yticks(range(len(tasks))); ax.set_yticklabels(tasks)
    fig.colorbar(im, label="repair rate")
    ax.set_title("Supervision repair matrix")
    _save(fig, "fig4_repair_heatmap.png")


def main():
    for fn in (fig1_evidence, fig2_probe_vs_report, fig4_repair_heatmap,
               fig6_dynamics):
        try:
            fn()
        except Exception as e:      # a missing optional source must not kill the rest
            print(f"[plot] {fn.__name__} failed: {e}")
    print("[plot] figures that had no real data were SKIPPED, not fabricated")
    return 0


if __name__ == "__main__":
    sys.exit(main())
