#!/usr/bin/env python3
"""Aggregate <outputs_root>/<dataset>/<method>/<seed>/<run_id>/final_metrics.json
into <outputs_root>/metrics/main_results.csv (spec §17) and audit the BUDGET
FAIRNESS of the training runs that produced them.

Fairness contract for the baselines (spec §8): same split, same model
revision, same trainable-parameter scope and optimizer-update budget. v1 wrote
three identical CSVs and never compared arms (review MJ-15). The audit is
written to budget_fairness.json; it does not block anything — it makes a
mismatched comparison visible.
"""
import csv
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from factroute.utils.config import load_config, resolve_paths, output_root, output_dir  # noqa: E402
from factroute.utils.provenance import write_json  # noqa: E402
from factroute.evaluation.fairness import compare_budgets  # noqa: E402

SMOKE_MARKERS = ("_overfit", "_limit")


def flat(m, prefix=""):
    row = {}
    for k, v in m.items():
        if isinstance(v, dict) and k not in ("provenance", "note", "generation",
                                             "confusion_matrix", "library_versions"):
            row.update(flat(v, prefix=f"{k}."))
        elif not isinstance(v, (dict, list)):
            row[f"{prefix}{k}"] = v
    return row


def main():
    cfg = resolve_paths(load_config("configs/base.yaml"))
    root = output_root(cfg)
    rows, metas = [], []
    for meta_path in sorted(glob.glob(os.path.join(root, "*", "*", "*", "*", "run_meta.json"))):
        base = os.path.dirname(meta_path)
        fm = os.path.join(base, "final_metrics.json")
        if not os.path.exists(fm):
            continue
        with open(meta_path) as f:
            meta = json.load(f)
        with open(fm) as f:
            metrics = json.load(f)
        rel = os.path.relpath(base, root)
        row = {"path": rel, **{k: meta.get(k) for k in
                               ("config_file", "config", "adapter", "seed", "dataset", "split",
                                "method", "run_id", "git_commit", "incomplete_metrics")},
               **flat({k: v for k, v in metrics.items() if k != "provenance"})}
        rows.append(row)
        if "optimizer_steps" in meta:
            metas.append(meta)
    metrics_dir = output_dir(cfg, "metrics")
    if rows:
        fields = sorted({k for r in rows for k in r})
        path = os.path.join(metrics_dir, "main_results.csv")
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        print(f"[tables] {len(rows)} runs -> {path}")
    else:
        print("[tables] no final_metrics.json found yet")

    full = [m for m in metas if not any(s in str(m.get("run_id", "")) for s in SMOKE_MARKERS)]
    audit = {}
    for ds in sorted({m["dataset"] for m in full}):
        arms = {m.get("method", m.get("run_id", "?")): m for m in full if m["dataset"] == ds}
        if len(arms) >= 2:
            audit[ds] = compare_budgets(arms)
    if audit:
        write_json(os.path.join(metrics_dir, "budget_fairness.json"), audit)
        for ds, a in audit.items():
            print(f"[tables] budget fairness ({ds}): fair={a['fair']} "
                  f"mismatches={sorted(a['mismatches'])} exposure_differs={sorted(a['exposure_differs'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
