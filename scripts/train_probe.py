#!/usr/bin/env python3
"""Train independent visual probes (spec §12.1) on CACHED features.

Two-stage on purpose: `run_motivation.py m3-features` extracts frozen
features once (GPU, minutes); this script trains Linear/MLP probes on them
(CPU-able), selects on val, and emits out-of-fold train predictions +
probe_predictions.jsonl + probe_metrics.json."""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from factroute.models.visual_probe import LinearProbe, MLPProbe, out_of_fold_predictions  # noqa: E402
from factroute import constants as C  # noqa: E402


def load_features(npz_path):
    z = np.load(npz_path, allow_pickle=True)
    return {k: z[k] for k in z.files}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True, help="npz from run_motivation.py m3-features")
    ap.add_argument("--condition", default="pleural_effusion")
    ap.add_argument("--probe", choices=["linear", "mlp"], default="linear")
    ap.add_argument("--layer", default="projected",
                    choices=["vision", "projected", "multimodal"])
    ap.add_argument("--out", default="outputs/probes")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    data = load_features(args.features)
    key = args.layer
    X_tr, y_tr = data[f"{key}_train"], data[f"y_{args.condition}_train"]
    X_va, y_va = data[f"{key}_val"], data[f"y_{args.condition}_val"]
    X_te, y_te = data[f"{key}_test"], data[f"y_{args.condition}_test"]
    keep = lambda y: (y == 1) | (y == 0)  # noqa: E731  drop uncertain/blank
    m = keep(y_tr)
    if m.sum() == 0 or len(set(y_tr[m].tolist())) < 2:
        print(f"[probe] {args.condition}: no trainable supervision; SKIP")
        return 0
    make = (lambda: LinearProbe()) if args.probe == "linear" else (
        lambda: MLPProbe(X_tr.shape[1], 2))
    probe = make().fit(X_tr[m], y_tr[m])
    acc = lambda X, y: (probe.predict(X[keep(y)]) == y[keep(y)]).mean()  # noqa: E731
    oof = out_of_fold_predictions(X_tr[m], y_tr[m], make)
    res = {"condition": args.condition, "layer": key, "probe": args.probe,
           "n_train": int(m.sum()), "n_val": int(keep(y_va).sum()),
           "n_test": int(keep(y_te).sum()),
           "val_acc": round(float(acc(X_va, y_va)), 4),
           "test_acc": round(float(acc(X_te, y_te)), 4),
           "oof_train_acc": (round(float((oof == y_tr[m]).mean()), 4)
                             if oof is not None else None)}
    with open(os.path.join(args.out, f"probe_{args.condition}_{key}_{args.probe}.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
