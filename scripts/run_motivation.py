#!/usr/bin/env python3
"""Motivation experiment drivers (Phase-2 authorised subset):

  m1            evidence availability statistics from extracted facts
                -> outputs/metrics/motivation1_report.md (+ csv)
  m3-features   extract frozen vision/projected features for probe training
                (GPU; small n by default — Phase 2 only verifies correctness)
"""
import argparse
import csv
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) or ".")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from _gpu_pin import pin_gpu_from_argv  # noqa: E402

pin_gpu_from_argv()

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from factroute.data.schemas import FactRecord, fact_source_distribution  # noqa: E402


def m1(args):
    files = [args.facts] if args.facts else sorted(
        f for f in __import__("glob").glob("outputs/facts/*.jsonl"))
    if not files:
        print("[m1] no fact files; run scripts/extract_facts.py first")
        return 1
    os.makedirs("outputs/metrics", exist_ok=True)
    rows = []
    md = ["# Motivation 1 — evidence availability (auto-generated)", ""]
    for ff in files:
        facts = []
        with open(ff) as f:
            for line in f:
                if line.strip():
                    facts.extend(FactRecord.from_dict(x)
                                 for x in json.loads(line)["facts"])
        dist = fact_source_distribution(facts)
        by_cond = {}
        for x in facts:
            k = (x.entity, x.required_evidence, x.evidence_availability)
            by_cond[k] = by_cond.get(k, 0) + 1
        rows.append({"file": ff, "n_facts": len(facts), **dist})
        md += [f"## `{ff}`", f"- {len(facts)} facts",
               "- source distribution (required|available): " + json.dumps(dist), ""]
    csv_path = "outputs/metrics/fact_source_distribution.csv"
    fields = sorted({k for r in rows for k in r})
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    md += ["CSV: `" + csv_path + "`",
           "", "NOTE: this measures evidence AVAILABILITY (rules), never image "
           "identifiability; sufficiency stays Unknown (spec §10)."]
    with open("outputs/metrics/motivation1_report.md", "w") as f:
        f.write("\n".join(md) + "\n")
    print(f"[m1] -> outputs/metrics/motivation1_report.md ({len(files)} files)")
    return 0


def m3_features(args):
    import torch
    from factroute.utils.config import load_config, resolve_paths, path_for
    from factroute.data.manifests import load_manifest
    from factroute.models.medgemma import MedGemmaBackbone
    from factroute import constants as C

    cfg = resolve_paths(load_config(f"configs/datasets/{args.dataset}.yaml"))
    backbone = MedGemmaBackbone(model_dir=path_for(cfg, "medgemma_dir"))
    backbone.load(weight_mode="frozen")

    feats = {}
    for split in ("train", "val", "test"):
        entries = load_manifest(os.path.join("data/processed", args.dataset), split)
        entries = [e for e in entries if len(e.image_paths) == 1][:args.limit]
        X_v, X_p, ys = [], [], {c: [] for c in C.CONDITIONS}
        for e in entries:
            try:
                img = Image.open(e.image_paths[0]).convert("RGB")
            except FileNotFoundError:
                continue
            pv = backbone.processor(text=["<start_of_image>"], images=[img],
                                    return_tensors="pt")["pixel_values"]
            pv = pv.to(backbone.device_name)
            X_v.append(backbone.extract_vision_features(pv, pooled=True)[0]
                       .float().cpu().numpy())
            X_p.append(backbone.extract_projected_features(pv, pooled=True)[0]
                       .float().cpu().numpy())
            for c in C.CONDITIONS:
                ys[c].append(-1 if e.labels[c] is None else int(e.labels[c]))
            if len(X_v) % 20 == 0:
                print(f"[m3-features] {split}: {len(X_v)}")
        feats[f"vision_{split}"] = np.array(X_v)
        feats[f"projected_{split}"] = np.array(X_p)
        feats[f"study_ids_{split}"] = np.array([e.study_id for e in entries])
        for c in C.CONDITIONS:
            feats[f"y_{c}_{split}"] = np.array(ys[c], dtype=int)
    out = f"outputs/probes/features_{args.dataset}.npz"
    os.makedirs("outputs/probes", exist_ok=True)
    np.savez_compressed(out, **feats)
    print(f"[m3-features] -> {out} ({time.strftime('%F %T')})")
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("m1")
    p1.add_argument("--facts", default=None)
    p3 = sub.add_parser("m3-features")
    p3.add_argument("--dataset", default="mimic_cxr")
    p3.add_argument("--limit", type=int, default=60,
                    help="studies per split (Phase-2 correctness runs; Phase 3 "
                         "raises the budget with user approval)")
    p3.add_argument("-g", "--gpu", default=None)
    args = ap.parse_args()
    return {"m1": m1, "m3-features": m3_features}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
