#!/usr/bin/env python3
"""Phase 3A M3 measurement chain (task H, CPU only, PILOT_ONLY).

Compares two layer-wise feature caches of the SAME studies (initial and final
checkpoint) extracted by `run_motivation.py m3-layers --studies-file ...`:

  verify   frozen-path check: the SHA-256 of the vision-tower and projector
           tensors recorded in both caches must be identical, and their
           extracted representations must agree up to a documented tolerance
  probes   logistic probes per observation x feature x cache through the
           committed `scripts/train_probe.py` (C chosen by patient-grouped CV
           inside the training rows; support rule; validation scored once)
  states   per-fact candidate types on the validation features from two
           instruments (probe on the projected visual representation, direct
           fact answer); the report instrument needs the unaudited rule parser
           and is therefore left Unknown

Every cache carries the hashes of the study manifests it was built from; two
caches built from different studies are refused.
"""
import argparse
import glob
import hashlib
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np  # noqa: E402

from factroute.utils.config import load_config, output_root, resolve_paths  # noqa: E402
from factroute.utils.provenance import run_identity, write_json  # noqa: E402
from factroute import constants as C  # noqa: E402
from factroute.data import label_semantics as LS  # noqa: E402
from factroute.models import probing  # noqa: E402
from factroute.models.visual_probe import LinearProbe  # noqa: E402

LABEL = "PILOT_ONLY"
IMAGE_FEATURES = ("vision", "projected", "lm_imageTokens@0.25", "lm_imageTokens@0.5",
                  "lm_imageTokens@0.75", "lm_imageTokens@1.0")
DEPTHS = ("0.25", "0.5", "0.75", "1.0")
TOL_REL = 1e-3          # documented tolerance for "unchanged" representations (bf16 kernels)


def _meta(z):
    return json.loads(str(z["meta"]))


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 22), b""):
            h.update(c)
    return h.hexdigest()


def _load(path):
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}, _meta(z)


def verify(cache_a, cache_b, path_a, path_b):
    za, ma = _load(cache_a)
    zb, mb = _load(cache_b)
    out = {"label": LABEL, "cache_a": {"file": os.path.basename(cache_a), "sha256": _sha(cache_a),
                                        "checkpoint": ma["cache_key"]["checkpoint"],
                                        "subsets": ma.get("subsets"), "frozen_path": ma.get("frozen_path"),
                                        "trainable_feature_path": ma.get("trainable_feature_path")},
           "cache_b": {"file": os.path.basename(cache_b), "sha256": _sha(cache_b),
                       "checkpoint": mb["cache_key"]["checkpoint"],
                       "subsets": mb.get("subsets"), "frozen_path": mb.get("frozen_path"),
                       "trainable_feature_path": mb.get("trainable_feature_path")}}
    same_subsets = ma.get("subsets") == mb.get("subsets")
    out["same_study_manifests"] = bool(same_subsets)
    fa, fb = (ma.get("frozen_path") or {}).get("sha256"), (mb.get("frozen_path") or {}).get("sha256")
    out["frozen_path_sha256_equal"] = (fa == fb) if (fa and fb) else None
    out["frozen_path_no_trainable_tensors"] = not (ma.get("trainable_feature_path") or mb.get("trainable_feature_path"))
    out["preprocessing_equal"] = ma["cache_key"]["preprocessing"] == mb["cache_key"]["preprocessing"]
    out["representations"] = {}
    for split in [s for s in ("train", "val") if f"study_ids|{s}" in za and f"study_ids|{s}" in zb]:
        same_ids = za[f"study_ids|{split}"].tolist() == zb[f"study_ids|{split}"].tolist()
        out["representations"][split] = {"n_studies": int(len(za[f"study_ids|{split}"])), "same_study_order": bool(same_ids)}
        if not same_ids:
            out["representations"][split]["status"] = "NOT_COMPARED: study order differs"
            continue
        for feat in ("vision", "projected"):
            a, b = za[f"{feat}|{split}"].astype(np.float64), zb[f"{feat}|{split}"].astype(np.float64)
            max_abs = float(np.abs(a - b).max())
            scale = float(np.abs(a).max()) or 1.0
            out["representations"][split][feat] = {
                "max_abs_diff": max_abs, "mean_abs_diff": float(np.abs(a - b).mean()),
                "max_rel_diff": max_abs / scale, "allclose": bool(np.allclose(a, b, rtol=TOL_REL, atol=TOL_REL * scale)),
                "tolerance": f"rtol=atol={TOL_REL}"}
        # the language-model features are EXPECTED to change (the adapter lives in the LM)
        for feat in IMAGE_FEATURES[2:]:
            a, b = za[f"{feat}|{split}"].astype(np.float64), zb[f"{feat}|{split}"].astype(np.float64)
            out["representations"][split][feat] = {"max_abs_diff": float(np.abs(a - b).max()),
                                                   "expected": "changes with the LM adapter"}
    frozen_ok = (out["frozen_path_sha256_equal"] is True
                 and all(r.get(f, {}).get("allclose") for s, r in out["representations"].items() for f in ("vision", "projected")))
    out["status"] = "ENGINEERING_VERIFIED" if frozen_ok and same_subsets else \
        ("FAILED: investigate before interpreting" if not frozen_ok else "BLOCKED: different study manifests")
    return out, za, zb, ma, mb


def run_probes(cache, out_dir, min_support, permutations, features_by_obs, log):
    os.makedirs(out_dir, exist_ok=True)
    made = []
    for obs, feats in features_by_obs.items():
        for feat in feats:
            slug = feat.replace("|", "-").replace("@", "-")
            name = f"probe_{obs}_{slug}_linear_cvselect.json"
            target = os.path.join(out_dir, name)
            if os.path.exists(target):
                made.append(target)
                continue
            cmd = [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "train_probe.py"),
                   "--features", cache, "--dataset", "mimic_cxr", "--condition", obs, "--feature", feat,
                   "--permutations", str(permutations), "--select-c", "cv", "--control-split", "val",
                   "--min-support", min_support, "--out", out_dir]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0 or not os.path.exists(target):
                err = res.stderr.strip()[-300:]
                kind = "SKIPPED" if ("no validation rows" in err or "is not in the cache" in err) else "FAILED"
                log(f"[m3] {kind} {obs} / {feat}: rc={res.returncode} {err}")
                continue
            made.append(target)
    return made


def _table(files):
    rows = []
    for f in files:
        d = json.load(open(f))
        r = d["report"]
        row = {"observation": d["condition"], "feature": d["feature"], "status": r.get("status"),
               "C": (r.get("fit") or {}).get("C"),
               "support_train": r.get("support_train"), "support_val": r.get("support_val")}
        if r.get("status") == "OK":
            v = r["val"]
            row.update({"val_auc": v["probe"]["roc_auc"], "val_auprc": v["probe"]["auprc"],
                        "val_balanced_accuracy": v["probe"]["balanced_accuracy"],
                        "val_macro_f1": v["probe"]["macro_f1"], "val_accuracy": v["probe"]["accuracy"],
                        "val_majority_rate": v["probe"]["majority_class_rate"],
                        "val_ece": v["probe"]["calibration"]["ece"], "val_brier": v["probe"]["calibration"]["brier"],
                        "undefined": v["probe"]["undefined"],
                        "cv_table": [(t["C"], t["cv_balanced_accuracy"]) for t in r["fit"]["table"]],
                        "shuffled_label_auc": r["shuffled_label_probe"]["roc_auc"],
                        "class_prior_auprc": v["class_prior"]["auprc"]})
            cf = r.get("cross_fitted_threshold") or {}
            row.update({"cf_threshold": cf.get("threshold"),
                        "cf_oof_balanced_accuracy": (cf.get("at_threshold") or {}).get("balanced_accuracy"),
                        "cf_oof_balanced_accuracy_at_0.5": (cf.get("at_0.5") or {}).get("balanced_accuracy"),
                        "cf_val_balanced_accuracy": (cf.get("val") or {}).get("balanced_accuracy"),
                        "cf_val_macro_f1": (cf.get("val") or {}).get("macro_f1")})
        rows.append(row)
    return rows


def fact_states(z, ma, min_auc=0.7):
    """Per-fact candidate types on the VALIDATION features from two instruments:
    a probe on the projected visual representation (fitted on the training
    features, C by patient-grouped CV) and the model's direct fact answer.
    The report instrument needs the unaudited rule parser and is NOT used, so
    nothing is called an expression failure: those facts stay Unknown."""
    from collections import Counter
    split = "val"
    ids = z[f"study_ids|{split}"].tolist()
    out = {}
    for obs in C.CONDITIONS:
        y_tr, yv = z.get(f"y|{obs}|train"), z.get(f"y|{obs}|{split}")
        if y_tr is None or yv is None:
            continue
        keep_tr, keep_v = probing.eligible_rows(y_tr), probing.eligible_rows(yv)
        ytr, yv_e = y_tr[keep_tr].astype(int), yv[keep_v].astype(int)
        block = {"n_facts_val": int(keep_v.sum()), "n_positive": int((yv_e == 1).sum()),
                 "n_negative": int((yv_e == 0).sum())}
        if len(np.unique(ytr)) < 2 or len(yv_e) == 0:
            out[obs] = {**block, "status": "NOT_TRAINABLE: training features hold one class"}
            continue
        Xtr, gtr = z["projected|train"][keep_tr], z["patient_ids|train"][keep_tr]
        chosen, _ = probing.select_C_by_cv(Xtr, ytr, gtr)
        probe = LinearProbe(C_=chosen if chosen else 1.0, seed=2026).fit(Xtr, ytr)
        Xv = z[f"projected|{split}"][keep_v]
        pred, p1 = probe.predict(Xv), probe.predict_proba(Xv)[:, 1]
        # supplementary decision rule: threshold cross-fitted inside the training rows
        thr, cf = probing.cross_fitted_threshold(Xtr, ytr, gtr, chosen if chosen else 1.0)
        pred_cf = (p1 >= thr).astype(int) if thr is not None else None
        pm = probing.binary_metrics(yv_e, p1)
        pm_cf = probing.binary_metrics(yv_e, p1, thr) if thr is not None else None
        n_tr = (int((ytr == 1).sum()), int((ytr == 0).sum()))
        reliable = bool(pm["roc_auc"] is not None and pm["roc_auc"] >= min_auc
                        and min(block["n_positive"], block["n_negative"]) >= 10      # validation
                        and min(n_tr) >= 30)                                        # training (probe table rule)
        qa, qa_ids = z.get(f"factqa|{obs}|{split}"), z.get(f"ids|factqa|{obs}|{split}")
        answer = {}
        if qa is not None and qa_ids is not None:
            for s, row in zip(qa_ids.tolist(), qa):
                answer[s] = ("YES", "NO", "UNCERTAIN")[int(np.argmax(row))]
        elig = [s for s, k in zip(ids, keep_v) if k]
        n_decided = n_decided_right = 0
        for i, s in enumerate(elig):
            if s in answer:
                n_decided += 1
                n_decided_right += int(answer[s] == ("YES" if yv_e[i] == 1 else "NO"))

        def typed(decisions):
            """Candidate types under one probe decision rule (fixed 0.5 or cross-fitted)."""
            c = Counter()
            for i, s in enumerate(elig):
                probe_right = bool(decisions[i] == yv_e[i])
                ref = "YES" if yv_e[i] == 1 else "NO"
                decided = None if s not in answer else (answer[s] == ref)
                if decided is None:
                    c["unknown:instrument_missing:decision"] += 1
                elif not reliable:
                    # no failure type without a reliable instrument (task H rule)
                    c["unknown:unreliable_probe"] += 1
                elif not probe_right:
                    c["acquisition_failure_candidate" if not decided else
                      "unknown:conflicting_measurements"] += 1
                elif not decided:
                    c["utilization_failure_candidate"] += 1
                else:
                    c["decided_and_decodable;expression_UNKNOWN"] += 1
            return dict(sorted(c.items()))

        out[obs] = {**block,
                    "probe": {"feature": "projected", "C": chosen, "val_auc": pm["roc_auc"],
                              "train_support": {"positive": n_tr[0], "negative": n_tr[1]},
                              "reliability_rule": "val AUROC >= min_auc, >= 10 / 10 validation and >= 30 / 30 training rows of each class",
                              "val_accuracy": pm["accuracy"], "val_balanced_accuracy": pm.get("balanced_accuracy"),
                              "cross_fitted_threshold": thr,
                              "val_balanced_accuracy_cross_fitted": (pm_cf or {}).get("balanced_accuracy"),
                              "cross_fitted_info": {k: v for k, v in (cf or {}).items() if k != "val"},
                              "reliable": reliable, "min_auc": min_auc},
                    "direct_fact_qa": {"n": n_decided, "n_correct": n_decided_right,
                                       "accuracy": round(n_decided_right / n_decided, 4) if n_decided else None},
                    "states": typed(pred),
                    "states_cross_fitted_threshold": typed(pred_cf) if pred_cf is not None else
                    {"status": "NOT_AVAILABLE: no cross-fitted threshold"}}
    return out


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    pv = sub.add_parser("verify")
    for a in ("--cache-a", "--cache-b"):
        pv.add_argument(a, required=True)
    pp = sub.add_parser("probes")
    for a in ("--cache", "--out"):
        pp.add_argument(a, required=True)
    pp.add_argument("--min-support", default="30,10")
    pp.add_argument("--permutations", type=int, default=20)
    ps = sub.add_parser("states")
    for a in ("--cache", "--out"):
        ps.add_argument(a, required=True)
    ps.add_argument("--min-auc", type=float, default=0.7)
    args = ap.parse_args()
    cfg = resolve_paths(load_config("configs/datasets/mimic_cxr.yaml"))
    if args.cmd == "verify":
        res, *_ = verify(args.cache_a, args.cache_b, None, None)
        write_json(os.path.join(output_root(cfg), "phase3a", "metrics", "m3_frozen_path_verification.json"),
                   {**res, **run_identity("configs/datasets/mimic_cxr.yaml", cfg, cfg["repo_root"])})
        print(json.dumps({k: res[k] for k in ("status", "frozen_path_sha256_equal", "same_study_manifests",
                                              "frozen_path_no_trainable_tensors")}, indent=1))
        for s, r in res["representations"].items():
            print(s, {f: r[f] for f in ("vision", "projected") if f in r})
    elif args.cmd == "probes":
        fbo = {}
        for obs in C.CONDITIONS:
            feats = list(IMAGE_FEATURES) + [f"lm_questionTokens@{d}|{obs}" for d in DEPTHS]
            fbo[obs] = feats
        files = run_probes(args.cache, args.out, args.min_support, args.permutations, fbo, print)
        rows = _table(files)
        write_json(os.path.join(args.out, "_table.json"), {"label": LABEL, "rows": rows,
                                                           **run_identity("configs/datasets/mimic_cxr.yaml", cfg, cfg["repo_root"])})
        print(f"[m3] {len(rows)} probe files -> {args.out}")
    elif args.cmd == "states":
        z, m = _load(args.cache)
        out = {"label": LABEL, "cache": os.path.basename(args.cache),
               "checkpoint": (m.get("cache_key") or {}).get("checkpoint"),
               "states": fact_states(z, m, args.min_auc),
               "note": "two instruments only (probe on projected visual features, direct fact answer); the report "
                       "instrument needs the unaudited rule parser and is NOT used; every type is a CANDIDATE",
               **run_identity("configs/datasets/mimic_cxr.yaml", cfg, cfg["repo_root"])}
        write_json(args.out, out)
        print(json.dumps({o: {k: v[k] for k in ("n_facts_val", "states") if k in v} for o, v in out["states"].items()},
                         indent=1)[:3000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
