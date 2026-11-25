#!/usr/bin/env python3
"""Motivation experiment drivers (Phase-2 authorised subset):

  m1            evidence availability statistics from extracted facts
                -> <outputs_root>/metrics/motivation1_report.md (+ csv + json)
  m3-features   extract frozen vision / projected features for probe training
                (GPU; small n by default — Phase 2 only verifies correctness)

All output paths come from configs/paths.yaml (outputs_root on the large
/data disk). v1 hard-coded `outputs/...` relative to the working directory
(review MJ-12).

M1 is a RULE-BASED measurement: the mention facts come from report_parser
(P=0.56 / R=0.49 against the stored labeler for positive mentions) and the
evidence rules are keyword rules. Its numbers are motivation-scale estimates
and must be reported with that caveat; they are not H1 evidence by themselves.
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

from factroute.utils.config import load_config, resolve_paths, path_for, output_dir, output_root, processed_dir  # noqa: E402,E501
from factroute.utils.provenance import run_identity, write_json  # noqa: E402
from factroute.data.schemas import FactRecord, fact_source_distribution  # noqa: E402
from factroute.data.fact_extractor import read_fact_cache  # noqa: E402
from factroute.data.report_parser import PARSER_VERSION  # noqa: E402
from factroute import constants as C  # noqa: E402

LABEL_BLANK = -9          # y_* marker for cells without a label (distinct from -1 = uncertain)
M1_NOTE = ("NOTE: this measures evidence AVAILABILITY with keyword rules over rule-parsed "
           "mentions (parser version %s); it is not image identifiability and sufficiency "
           "stays Unknown (spec §10). Smoke-scale samples are not research numbers.")


def _split_of(path):
    for split in ("train", "val", "test"):
        if f"_{split}_" in os.path.basename(path):
            return split
    return "unknown"


def m1(args):
    cfg = resolve_paths(load_config("configs/base.yaml"))
    facts_dir = os.path.join(output_root(cfg), "facts")
    files = [args.facts] if args.facts else (
        sorted(f for f in os.listdir(facts_dir) if f.endswith(".jsonl"))
        if os.path.isdir(facts_dir) else [])
    if not files:
        print("[m1] no fact files; run scripts/extract_facts.py first")
        return 1
    metrics_dir = output_dir(cfg, "metrics")
    rows, md = [], ["# Motivation 1 — evidence availability (auto-generated)", ""]
    stats = {"parser_version": PARSER_VERSION, "files": []}
    for name in files:
        ff = name if args.facts else os.path.join(facts_dir, name)
        name = os.path.basename(ff)
        try:
            records = read_fact_cache(ff)           # refuses caches without provenance
        except FileNotFoundError as err:
            print(f"[m1] {name}: {err}")
            return 1
        facts = [FactRecord.from_dict(x) for r in records for x in r["facts"]]
        if not facts:
            continue
        dist = fact_source_distribution(facts)
        unavailable = sum(n for k, n in dist.items() if k.endswith("|unavailable"))
        mention_like = sum(n for k, n in dist.items() if not k.startswith("current_image|"))
        row = {"file": name, "split": _split_of(ff), "n_studies": len(records),
               "n_facts": len(facts), "n_unavailable": unavailable,
               "frac_not_current_image": round(mention_like / len(facts), 4), **dist}
        rows.append(row)
        stats["files"].append(row)
        md += [f"## `{name}` (split: {row['split']})", f"- {len(facts)} facts from "
               f"{len(records)} studies",
               "- required_evidence|availability: " + json.dumps(dist),
               f"- facts whose required evidence is NOT the current image: "
               f"{mention_like} ({100 * mention_like / len(facts):.1f}%)", ""]
    csv_path = os.path.join(metrics_dir, "fact_source_distribution.csv")
    fields = sorted({k for r in rows for k in r})
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    md += ["CSV: `" + csv_path + "`", "", M1_NOTE % PARSER_VERSION]
    with open(os.path.join(metrics_dir, "motivation1_report.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    write_json(os.path.join(metrics_dir, "motivation1_stats.json"), stats)
    for r in rows:
        print(f"[m1] {r['file']}: {r['n_facts']} facts / {r['n_studies']} studies, "
              f"{100 * r['frac_not_current_image']:.1f}% need evidence other than the current image")
    print(f"[m1] -> {metrics_dir}/motivation1_report.md ({len(rows)} files)")
    return 0


def _study_image_feature(backbone, images):
    """Study-level features: mean over the study's images (MIMIC studies carry
    exactly one image; IU X-ray studies carry two views)."""
    vis, proj = [], []
    for img in images:
        pv = backbone.processor(text=["<start_of_image>"], images=[img],
                                add_special_tokens=False, return_tensors="pt")["pixel_values"]
        v, p = backbone.extract_vision_and_projected(pv.to(backbone.device_name))
        vis.append(v[0].float().cpu().numpy())
        proj.append(p[0].float().cpu().numpy())
    return np.mean(vis, axis=0), np.mean(proj, axis=0)


def m3_features(args):
    from factroute.data.manifests import load_manifest
    from factroute.models.medgemma import MedGemmaBackbone

    cfg = resolve_paths(load_config(f"configs/datasets/{args.dataset}.yaml"))
    backbone = MedGemmaBackbone(model_dir=path_for(cfg, "medgemma_dir"))
    backbone.load(weight_mode="frozen")
    feats, n_multi, n_missing = {}, 0, 0
    for split in ("train", "val", "test"):
        entries = load_manifest(processed_dir(cfg, args.dataset), split)[:args.limit]
        X_v, X_p, ys, ids, pats = [], [], {c: [] for c in C.CONDITIONS}, [], []
        for e in entries:
            try:
                images = [Image.open(p).convert("RGB") for p in e.image_paths]
            except FileNotFoundError:
                n_missing += 1
                continue                      # ids/features stay aligned
            n_multi += len(images) > 1
            v, p = _study_image_feature(backbone, images)
            X_v.append(v)
            X_p.append(p)
            ids.append(e.study_id)
            pats.append(e.patient_id)
            for c in C.CONDITIONS:            # -1 = uncertain, LABEL_BLANK = no label
                ys[c].append(LABEL_BLANK if e.labels[c] is None else int(e.labels[c]))
            if len(ids) % 20 == 0:
                print(f"[m3-features] {split}: {len(ids)}")
        feats[f"vision_{split}"] = np.array(X_v)
        feats[f"projected_{split}"] = np.array(X_p)
        feats[f"study_ids_{split}"] = np.array(ids)
        feats[f"patient_ids_{split}"] = np.array(pats)
        for c in C.CONDITIONS:
            feats[f"y_{c}_{split}"] = np.array(ys[c], dtype=np.int64)
    meta = {"dataset": args.dataset, "limit_per_split": args.limit,
            "feature": "frozen SigLIP vision tower / + multi-modal projector, mean over "
                       "sequence and over the study's images",
            "label_markers": {"1": "positive", "0": "negative-or-unmentioned",
                              "-1": "uncertain", str(LABEL_BLANK): "no label"},
            "n_multi_image_studies": n_multi, "n_missing_images": n_missing,
            "created": time.strftime("%F %T"), **run_identity(f"configs/datasets/{args.dataset}.yaml",
                                                              cfg, cfg["repo_root"])}
    probes_dir = output_dir(cfg, "probes")
    out = os.path.join(probes_dir, f"features_{args.dataset}.npz")
    np.savez_compressed(out, meta=json.dumps(meta), **feats)
    print(f"[m3-features] -> {out} | multi-image studies {n_multi}, missing images {n_missing} "
          f"({time.strftime('%F %T')})")
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("m1")
    p1.add_argument("--facts", default=None)
    p3 = sub.add_parser("m3-features")
    p3.add_argument("--dataset", default="mimic_cxr", choices=["mimic_cxr", "iu_xray"])
    p3.add_argument("--limit", type=int, default=60,
                    help="studies per split (Phase-2 correctness runs; Phase 3 "
                         "raises the budget with user approval)")
    p3.add_argument("-g", "--gpu", default=None)
    args = ap.parse_args()
    return {"m1": m1, "m3-features": m3_features}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
