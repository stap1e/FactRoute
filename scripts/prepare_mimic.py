#!/usr/bin/env python3
"""Build MIMIC-CXR manifests: <processed_root>/mimic_cxr/{train,val,test}.jsonl
+ split_audit.json + dataset_statistics.json + manifest.sha1 + label_source_audit.json.
Uses the split from the source annotation (never re-splits); --limit N per split
for smoke runs (the full build is the default and takes ~20 s).

Label sources (task A): when paths.yaml declares `mimic_official_dir`, the official
mimic-cxr-2.0.0-chexpert.csv is joined per study as `explicit_labels` (0.0 = negated
mention, blank = no polarity) and the official split table verifies that the
annotation's split is the official record split. Both tables are only read.

Exit code 1 when the audit finds a patient overlap between splits or a label
cell where the annotation contradicts the official table."""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from factroute.utils.config import load_config, resolve_paths, path_for, processed_dir  # noqa: E402
from factroute.data.mimic_cxr import load_source  # noqa: E402
from factroute.data import label_sources as LS  # noqa: E402
from factroute.data.manifests import write_manifests  # noqa: E402

DATASET = "mimic_cxr"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None,
                    help="per-split study limit (smoke only)")
    ap.add_argument("--out", default=None,
                    help="manifest directory (default: <processed_root>/mimic_cxr)")
    args = ap.parse_args()

    cfg = resolve_paths(load_config(f"configs/datasets/{DATASET}.yaml"))
    root = path_for(cfg, cfg["data"]["root_key"])
    out = args.out or processed_dir(cfg, DATASET)
    official = cfg["resolved_paths"].get("mimic_official_dir")
    print(f"[prepare] loading {root}/annotation.json ...")
    entries = load_source(root, official_dir=official)
    if args.limit:
        by_split = {}
        for e in entries:
            by_split.setdefault(e.split, []).append(e)
        entries = []
        for split, items in by_split.items():
            entries.extend(items[:args.limit])
        print(f"[prepare] SMOKE build: {args.limit}/split")
    paths, audit, stats = write_manifests(entries, out)
    print(f"[prepare] wrote {len(entries)} studies -> {out}")
    print(f"[prepare] split audit: patient_disjoint={audit['patient_disjoint']} "
          f"n_studies={audit['n_studies']} n_multi_image_studies={audit['n_multi_image_studies']}")

    agreement = LS.label_agreement(entries)
    print(f"[prepare] explicit-negative source covers "
          f"{agreement['n_studies_with_explicit_source']}/{agreement['n_studies']} studies; "
          f"contradicting cells: {agreement['contradictions']}")
    if not agreement["n_studies_with_explicit_source"]:
        print("[prepare] WARNING: no explicit-negative source — every stored 0.0 stays "
              "'negative or unlabelled' and is masked from supervision")
    split_prov = None
    if official:
        split_file = os.path.join(official, LS.SPLIT_FILE)
        if os.path.exists(split_file):
            split_prov = LS.split_provenance(entries, LS.load_official_split(split_file))
            print(f"[prepare] official-split check: {split_prov['n_with_official_split']}"
                  f"/{split_prov['n_studies']} studies found, all_match={split_prov['all_match']}")
    with open(os.path.join(out, "label_source_audit.json"), "w") as f:
        json.dump({"label_agreement": agreement, "split_provenance": split_prov}, f, indent=1)

    problems = list(audit["problems"])
    if agreement["contradictions"]:
        problems.append(f"{agreement['contradictions']} label cells contradict the official table")
    if problems:
        print("[prepare] PROBLEMS:", problems)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
