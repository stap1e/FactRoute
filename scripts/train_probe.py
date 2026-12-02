#!/usr/bin/env python3
"""Train probes on CACHED features and report them with their controls (task C).

Two-stage on purpose: `run_motivation.py m3-layers` (or the older
`m3-features`) extracts frozen features once (GPU); this script fits probes on
them (CPU-able) and writes probe_<cond>_<feature>_<kind>.json.

Cache formats
  layers-v1  keys "{feature}|{split}" with y|<cond>|<split>, study_ids|<split>,
             patient_ids|<split>; question-specific features carry their own
             row ids ids|<feature>|<split>
  legacy     keys "<layer>_<split>" with y_<cond>_<split> (m3-features)

Protocol (models.probing): labels only from supervision-eligible cells (1 =
positive, 0 = EXPLICIT negative); fit on train; regularisation C chosen on val
only; test scored once; linear probe = primary instrument. Reported per split:
AUROC, AUPRC, balanced accuracy, macro-F1, calibration (ECE, Brier), valid
counts — a metric without class support is `null` and listed under
`undefined`. Controls: majority-class, class-prior, shuffled-label probe,
patient-grouped out-of-fold, and (when the cache holds them) the model's direct
fact answer and report-derived statements.

A probe measures linear decodability of a report-derived label in a frozen
representation. It is not image truth, and smoke-scale numbers are not evidence
for or against any hypothesis.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from factroute.utils.config import load_config, resolve_paths, output_root  # noqa: E402
from factroute.utils.provenance import run_identity, write_json  # noqa: E402
from factroute.models import probing  # noqa: E402
from factroute.models.visual_probe import MLPProbe  # noqa: E402


def _sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 22), b""):
            h.update(c)
    return h.hexdigest()


def load_features(npz_path):
    z = np.load(npz_path, allow_pickle=True)
    return {k: z[k] for k in z.files}


def _rows(data, feature, condition, split):
    """(X, y, groups, study_ids) of one feature x observation x split."""
    layered = "study_ids|train" in data                      # the FORMAT is decided by the cache
    empty = (np.zeros((0, 0)), np.zeros((0,), dtype=int), np.zeros((0,), dtype=str), np.zeros((0,), dtype=str))
    if layered and (f"study_ids|{split}" not in data or f"y|{condition}|{split}" not in data):
        return empty                                         # split not in the cache (Phase 3A: no test)
    if layered:
        ids = data[f"study_ids|{split}"]
        y = data[f"y|{condition}|{split}"]
        groups = data[f"patient_ids|{split}"]
        x = data[f"{feature}|{split}"]
        row_ids = data.get(f"ids|{feature}|{split}")
    else:
        ids = data[f"study_ids_{split}"]
        y = data[f"y_{condition}_{split}"]
        groups = data[f"patient_ids_{split}"]
        x = data[f"{feature}_{split}"]
        row_ids = None
    if row_ids is not None:                        # question-specific subset of rows
        pos = {s: i for i, s in enumerate(ids.tolist())}
        idx = np.array([pos[s] for s in row_ids.tolist()])
        return x, y[idx], groups[idx], row_ids
    return x, y, groups, ids


def _comparisons(data, condition, split, y, ids):
    """Direct fact answer and report-derived statement, when cached."""
    out = {}
    layered = f"study_ids|{split}" in data
    qa = data.get(f"factqa|{condition}|{split}")
    if qa is not None:
        qa_ids = data.get(f"ids|factqa|{condition}|{split}")
        if qa_ids is None or (ids is not None and qa_ids.tolist() == ids.tolist()):
            out["direct_fact_qa"] = probing.factqa_metrics(qa, y)
    key = (f"report_fact_{condition}|{split}" if layered
           else f"report_fact_{condition}_{split}")
    if key in data:
        codes = data[key]
        if ids is None or len(codes) == len(y):
            out["report_derived_statement"] = probing.report_fact_metrics(codes, y)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=None,
                    help="npz from run_motivation.py m3-layers / m3-features (default: the "
                         "legacy <outputs_root>/probes/features_<dataset>.npz)")
    ap.add_argument("--dataset", default="mimic_cxr")
    ap.add_argument("--condition", default="pleural_effusion")
    ap.add_argument("--probe", choices=["linear", "mlp"], default="linear")
    ap.add_argument("--layer", default=None, choices=["vision", "projected"],
                    help="legacy alias for --feature vision | projected")
    ap.add_argument("--feature", default=None,
                    help="feature key, e.g. 'projected', 'lm_imageTokens@0.5', "
                         "'lm_questionTokens@1.0|pleural_effusion'")
    ap.add_argument("--tune-threshold", action="store_true",
                    help="choose the decision threshold on the validation split (default 0.5)")
    ap.add_argument("--permutations", type=int, default=5)
    ap.add_argument("--select-c", choices=["val", "cv"], default="val",
                    help="'val': C chosen on the validation split (Phase-2 protocol); 'cv': C chosen by "
                         "patient-grouped cross-validation inside the TRAINING rows, validation scored once")
    ap.add_argument("--cv-folds", type=int, default=5)
    ap.add_argument("--min-support", default=None,
                    help="e.g. 30,10: skip observations with fewer than 30 rows of a class in train or "
                         "10 in val (reported as NOT_TRAINABLE with the counts)")
    ap.add_argument("--out-tag", default="", help="appended to the output file name")
    ap.add_argument("--control-split", choices=["test", "val"], default="test",
                    help="split on which the shuffled-label control is scored (val when the cache has no test)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    feature = args.feature or args.layer
    if not feature:
        raise SystemExit("pass --feature <key> (or the legacy --layer vision|projected)")
    cfg = resolve_paths(load_config("configs/base.yaml"))
    path = args.features or os.path.join(output_root(cfg), "probes", f"features_{args.dataset}.npz")
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found: run scripts/run_motivation.py m3-layers")
    out_dir = args.out or os.path.join(output_root(cfg), "probes")
    os.makedirs(out_dir, exist_ok=True)
    data = load_features(path)
    if f"{feature}|val" not in data and f"{feature}_val" not in data:
        raise SystemExit(f"feature {feature!r} has no validation rows in {os.path.basename(path)}")
    if f"{feature}|train" not in data and f"{feature}_train" not in data:
        raise SystemExit(f"feature {feature!r} is not in the cache {os.path.basename(path)}")

    parts = {s: _rows(data, feature, args.condition, s) for s in ("train", "val", "test")}
    X_tr, y_tr, g_tr, _ = parts["train"]
    res = {"condition": args.condition, "feature": feature, "probe_kind": args.probe,
           "features_file": os.path.basename(path),
           "cache_key": (json.loads(str(data["meta"])).get("cache_key") if "meta" in data else None),
           **run_identity("configs/base.yaml", cfg, cfg["repo_root"]),
           "primary_instrument": args.probe == "linear", "select_c": args.select_c,
           "features_file_sha256": _sha256(path),
           "note": "linear decodability of a report-derived label in a frozen representation; "
                   "not image truth; smoke scale is not evidence"}
    if args.probe == "linear":
        min_support = (dict(zip(("train", "val"), (int(x) for x in args.min_support.split(","))))
                       if args.min_support else None)
        report = probing.probe_report(X_tr, y_tr, parts["val"][0], parts["val"][1],
                                      parts["test"][0], parts["test"][1], groups_tr=g_tr,
                                      tune_threshold=args.tune_threshold,
                                      n_permutations=args.permutations, selection=args.select_c,
                                      cv_folds=args.cv_folds, min_support=min_support,
                                      control_split=args.control_split)
    else:
        report = _mlp_report(parts, data, args)
    for split in ("val", "test"):
        report.setdefault(split, {})
        report[split]["comparisons"] = _comparisons(data, args.condition, split,
                                                     parts[split][1], parts[split][3])
    res["report"] = report
    slug = feature.replace("|", "-").replace("@", "-")
    name = (f"probe_{args.condition}_{args.layer}_{args.probe}.json" if args.layer
            else f"probe_{args.condition}_{slug}_{args.probe}.json")
    if args.select_c == "cv":
        name = name[:-5] + "_cvselect.json"                 # never overwrites a Phase-2 result
    if args.out_tag:
        name = name[:-5] + f"_{args.out_tag}.json"
    out = os.path.join(out_dir, name)
    write_json(out, res)
    print(json.dumps(res, indent=1, default=str))
    return 0


def _mlp_report(parts, data, args):
    """Sensitivity analysis only: the non-linear probe is never the primary result."""
    from factroute.models.visual_probe import out_of_fold_predictions, probe_metrics
    X_tr, y_tr, g_tr, _ = parts["train"]
    keep = probing.eligible_rows(y_tr)
    X_tr, y_tr, g_tr = X_tr[keep], y_tr[keep].astype(int), g_tr[keep]
    out = {"status": "NOT_TRAINABLE: the training rows hold one class"}
    if len(np.unique(y_tr)) < 2:
        return out
    probe = MLPProbe(X_tr.shape[1], 2).fit(X_tr, y_tr)
    out = {"status": "OK", "probe": {"kind": "2-layer MLP (256 hidden)", "non_primary": True},
           "n_eligible": {}}
    for split in ("val", "test"):
        X, y, _, _ = parts[split]
        k = probing.eligible_rows(y)
        X, y = X[k], y[k].astype(int)
        out["n_eligible"][split] = int(k.sum())
        pred = probe.predict(X)
        out[split] = {"probe": probe_metrics(y, pred), **probing.baselines(y_tr, y)}
    oof = out_of_fold_predictions(X_tr, y_tr, lambda: MLPProbe(X_tr.shape[1], 2), groups=g_tr)
    out["train_out_of_fold"] = ({"available": True, **probe_metrics(y_tr, oof[0])} if oof
                                else {"available": False})
    return out


if __name__ == "__main__":
    sys.exit(main())
