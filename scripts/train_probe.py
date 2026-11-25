#!/usr/bin/env python3
"""Train independent visual probes (spec §12.1) on CACHED features.

Two-stage on purpose: `run_motivation.py m3-features` extracts frozen features
once (GPU); this script trains Linear/MLP probes on them (CPU-able), evaluates
on val and test, and emits PATIENT-GROUPED out-of-fold train predictions +
probe_<cond>_<layer>_<kind>.json.

Reported per split: accuracy, balanced accuracy, per-class recall, the
majority-class rate and ROC-AUC. Accuracy alone was the only number v1
reported; for conditions where ~90% of studies share one label a probe that
always answers the majority class scores ~0.9 (review MJ-06).
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from factroute.utils.config import load_config, resolve_paths, output_root  # noqa: E402
from factroute.utils.provenance import run_identity, write_json  # noqa: E402
from factroute.models.visual_probe import (LinearProbe, MLPProbe,  # noqa: E402
                                           out_of_fold_predictions, probe_metrics)


def load_features(npz_path):
    z = np.load(npz_path, allow_pickle=True)
    return {k: z[k] for k in z.files}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=None,
                    help="npz from run_motivation.py m3-features (default: "
                         "<outputs_root>/probes/features_<dataset>.npz)")
    ap.add_argument("--dataset", default="mimic_cxr")
    ap.add_argument("--condition", default="pleural_effusion")
    ap.add_argument("--probe", choices=["linear", "mlp"], default="linear")
    ap.add_argument("--layer", default="projected", choices=["vision", "projected"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = resolve_paths(load_config("configs/base.yaml"))
    features = args.features or os.path.join(output_root(cfg), "probes",
                                             f"features_{args.dataset}.npz")
    out_dir = args.out or os.path.join(output_root(cfg), "probes")
    if not os.path.exists(features):
        raise SystemExit(f"{features} not found: run scripts/run_motivation.py m3-features")
    os.makedirs(out_dir, exist_ok=True)

    data = load_features(features)
    key = args.layer
    groups = {s: data.get(f"patient_ids_{s}") for s in ("train", "val", "test")}
    if groups["train"] is None:
        raise SystemExit("the feature cache has no patient_ids_*: re-extract it with "
                         "run_motivation.py m3-features (patient-grouped OOF is required)")
    keep = lambda y: (y == 1) | (y == 0)                      # noqa: E731  drop uncertain/blank
    y_tr = data[f"y_{args.condition}_train"]
    m = keep(y_tr)
    if m.sum() == 0 or len(set(y_tr[m].tolist())) < 2:
        print(f"[probe] {args.condition}: no trainable supervision; SKIP")
        return 0
    make = (lambda: LinearProbe()) if args.probe == "linear" else \
        (lambda: MLPProbe(data[f"{key}_train"].shape[1], 2))
    X_tr = data[f"{key}_train"][m]
    probe = make().fit(X_tr, y_tr[m])
    res = {"condition": args.condition, "layer": key, "probe": args.probe,
           "n_train": int(m.sum()),
           "n_train_dropped_uncertain_or_blank": int((~m).sum()),
           "n_train_patients": int(len(np.unique(groups["train"][m]))),
           **run_identity("configs/base.yaml", cfg, cfg["repo_root"]),
           "features_file": os.path.basename(features)}
    for split in ("val", "test"):
        y = data[f"y_{args.condition}_{split}"]
        k = keep(y)
        X = data[f"{key}_{split}"][k]
        res[split] = probe_metrics(y[k], probe.predict(X),
                                   y_score=probe.predict_proba(X) if args.probe == "linear" else None)
    oof = out_of_fold_predictions(X_tr, y_tr[m], make, groups=groups["train"][m])
    if oof is None:
        res["oof_train"] = None
    else:
        oof_pred, grouped = oof
        res["oof_train"] = {**probe_metrics(y_tr[m], oof_pred), "patient_grouped": grouped}
        # row-wise OOF for comparison: shows how much same-patient leakage inflated v1-style folds
        row = out_of_fold_predictions(X_tr, y_tr[m], make, groups=None)
        if row is not None:
            res["oof_train_rowwise_for_comparison"] = probe_metrics(y_tr[m], row[0])
    path = os.path.join(out_dir, f"probe_{args.condition}_{key}_{args.probe}.json")
    write_json(path, res)
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
