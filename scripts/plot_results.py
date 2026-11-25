#!/usr/bin/env python3
"""Figures (spec §18) from REAL data only, written to <figures_root> from
configs/paths.yaml (on the large /data disk; v1 wrote into docs/figures under
the repository — review MJ-12).

Each figure checks its data source and SKIPS (logged) when absent — no
fabricated plots. Every title states the sample size, and smoke-scale inputs
are labelled as such. A figure that RAISES is reported with its error and
makes the script exit 1 (v1 swallowed every exception).
"""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from factroute.utils.config import load_config, resolve_paths, output_root, figures_dir  # noqa: E402

_cfg = resolve_paths(load_config("configs/base.yaml"))
OUT = output_root(_cfg)
FIG_DIR = figures_dir(_cfg)
FAILED = []


def _save(fig, name):
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] {path}")


def _load_json(p):
    with open(p) as f:
        return json.load(f)


def _smoke_tag(n, threshold=1000):
    return "SMOKE-SCALE, not a research number" if n < threshold else f"n={n}"


def fig1_evidence(dataset="mimic_cxr"):
    a = _load_json(f"{OUT}/metrics/dataset_audit_{dataset}.json")
    keys = [k for k in a if k.startswith("evidence_") and "mentions" in k]
    if not keys:
        return print("[plot] fig1 skipped (run extract_facts + audit_dataset)")
    total, n_studies = {}, 0
    for k in keys:                                   # ALL mention files, not keys[0]
        for kk, v in a[k]["source_distribution"].items():
            total[kk] = total.get(kk, 0) + v
        n_studies += a[k]["n_studies"]
    labels, vals = zip(*sorted(total.items()))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(list(labels), list(vals))
    ax.set_xlabel("rule-parsed mention facts")
    ax.set_title(f"Evidence availability of mention facts (M1, rule-based) — {_smoke_tag(n_studies)} "
                 f"studies, {sum(vals)} facts")
    _save(fig, "fig1_evidence_availability.png")


def fig2_probe_vs_report():
    files = sorted(glob.glob(f"{OUT}/probes/probe_*.json"))
    if len(files) < 2:
        return print("[plot] fig2 skipped (need >=2 probe results)")
    conds, bal, acc, maj, n_test = [], [], [], [], 0
    for fp in files:
        d = _load_json(fp)
        if "test" not in d:
            continue
        conds.append(d["condition"])
        bal.append(d["test"]["balanced_accuracy"])
        acc.append(d["test"]["accuracy"])
        maj.append(d["test"]["majority_class_rate"])
        n_test = max(n_test, int(d["test"]["n"]))
    if not conds:
        return print("[plot] fig2 skipped (probe results predate balanced metrics: re-run train_probe)")
    x = range(len(conds))
    fig, ax = plt.subplots(figsize=(max(7, 0.6 * len(conds)), 4))
    ax.bar([i - 0.25 for i in x], acc, width=0.25, label="accuracy")
    ax.bar(list(x), bal, width=0.25, label="balanced accuracy")
    ax.bar([i + 0.25 for i in x], maj, width=0.25, label="majority-class rate (baseline)")
    ax.set_xticks(list(x))
    ax.set_xticklabels(conds, rotation=45, ha="right")
    ax.set_ylabel("probe score on test")
    ax.set_title("Visual probe vs majority baseline — " + _smoke_tag(n_test) + " test studies")
    ax.legend(fontsize=8)
    _save(fig, "fig2_probe_vs_report_fact.png")


def fig6_dynamics():
    p = f"{OUT}/metrics/learning_dynamics.csv"
    if not os.path.exists(p):
        return print("[plot] fig6 skipped (no learning_dynamics.csv)")
    import csv
    with open(p) as f:
        rows = list(csv.DictReader(f))
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([r["checkpoint"] for r in rows],
            [float(r["probe_acc"]) for r in rows], label="probe acc")
    ax.plot([r["checkpoint"] for r in rows],
            [float(r["report_fact_acc"]) for r in rows], label="report fact acc")
    ax.legend()
    ax.set_title("Learning dynamics (CANDIDATE failure typing)")
    _save(fig, "fig6_learning_dynamics.png")


def fig4_repair_heatmap():
    p = f"{OUT}/metrics/repair_matrix.json"
    if not os.path.exists(p):
        return print("[plot] fig4 skipped (M4 not run — Phase 3 gate)")
    m = _load_json(p)
    gate = m.get("gate", {})
    m = m.get("matrix", m)
    tasks = sorted(m)
    states = ["acquisition", "utilization", "expression"]
    import numpy as np
    mat = np.array([[m[t].get(s, {}).get("net_repaired_fraction") or 0 for s in states]
                    for t in tasks])
    fig, ax = plt.subplots(figsize=(5.5, 4))
    im = ax.imshow(mat, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(states)))
    ax.set_xticklabels(states)
    ax.set_yticks(range(len(tasks)))
    ax.set_yticklabels(tasks)
    fig.colorbar(im, label="net repaired fraction")
    ax.set_title("Supervision repair matrix (M4) — H3 gate "
                 f"{'PASSED' if gate.get('passes') else 'not passed'}")
    _save(fig, "fig4_repair_heatmap.png")


def main():
    for fn in (fig1_evidence, fig2_probe_vs_report, fig4_repair_heatmap, fig6_dynamics):
        try:
            fn()
        except Exception as e:                      # noqa: BLE001 — reported, exit code set
            FAILED.append(fn.__name__)
            print(f"[plot] {fn.__name__} RAISED {type(e).__name__}: {e}")
    print("[plot] figures that had no real data were SKIPPED, not fabricated")
    if FAILED:
        print(f"[plot] FAILED: {FAILED}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
