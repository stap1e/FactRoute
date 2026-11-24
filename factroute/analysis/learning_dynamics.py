"""Learning dynamics (spec §12.5): probe/report/fact metrics per checkpoint.

Sweeps {initial, early, middle, final} checkpoints; per checkpoint records
probe accuracy / report fact accuracy / candidate failure rates. The
failure-type rates are CANDIDATE categories (spec §12.2: never presented as
confirmed causal types).
"""
import csv
import os


def candidate_failure_types(probe_pred, probe_ok_mask, report_pred, report_ok_mask):
    """Element-wise candidate classification (§12.2 table).

    probe/report preds aligned per (study, fact); *_ok_mask marks label
    reliability. Returns counts per candidate category + unclassified."""
    counts = {"acquisition": 0, "utilization": 0, "expression": 0,
              "language_shortcut_or_probe_limit": 0, "success": 0,
              "unclassified": 0}
    for pp, pok, rp, rok in zip(probe_pred, probe_ok_mask, report_pred, report_ok_mask):
        if not (pok and rok):
            counts["unclassified"] += 1
        elif pp and rp:
            counts["success"] += 1
        elif pp and not rp:
            counts["utilization"] += 1
        elif not pp and not rp:
            counts["acquisition"] += 1
        elif not pp and rp:
            counts["language_shortcut_or_probe_limit"] += 1
    total = sum(counts.values()) or 1
    return {k: {"count": v, "rate": round(v / total, 4)} for k, v in counts.items()}


def write_learning_dynamics(rows, out_csv):
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    fields = ["checkpoint", "probe_acc", "report_fact_acc", "failure_counts"]
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return out_csv
