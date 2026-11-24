#!/usr/bin/env python3
"""Aggregate outputs/**/final_metrics.json into main_results.csv /
baseline_results.csv / efficiency_results.csv (spec §17)."""
import csv
import glob
import json
import os
import sys

OUT_DIR = "outputs/metrics"


def flat(m, prefix=""):
    row = {}
    for k, v in m.items():
        if isinstance(v, dict) and k not in ("provenance", "note"):
            row.update(flat(v, prefix=f"{k}."))
        elif not isinstance(v, (dict, list)):
            row[f"{prefix}{k}"] = v
    return row


def main():
    rows = []
    for meta_path in sorted(glob.glob("outputs/*/*/*/*/run_meta.json")):
        base = os.path.dirname(meta_path)
        fm = os.path.join(base, "final_metrics.json")
        if not os.path.exists(fm):
            continue
        with open(meta_path) as f:
            meta = json.load(f)
        with open(fm) as f:
            metrics = json.load(f)
        row = {"path": base, **{k: meta.get(k) for k in
                                ("config", "adapter", "seed", "dataset", "split")},
               **flat({k: v for k, v in metrics.items() if k != "provenance"})}
        rows.append(row)
    if not rows:
        print("[tables] no final_metrics.json found yet")
        return 0
    os.makedirs(OUT_DIR, exist_ok=True)
    fields = sorted({k for r in rows for k in r})
    for name in ("main_results.csv", "baseline_results.csv",
                 "efficiency_results.csv"):
        with open(os.path.join(OUT_DIR, name), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)      # same rows until method tags diverge (Phase 3)
    print(f"[tables] {len(rows)} runs -> {OUT_DIR}/{{main,baseline,efficiency}}_results.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
