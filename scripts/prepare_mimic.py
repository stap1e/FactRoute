#!/usr/bin/env python3
"""Build MIMIC-CXR manifests: data/processed/mimic_cxr/{train,val,test}.jsonl
+ split_audit.json + dataset_statistics.json. Uses the official split from
the source annotation; --limit N per split for smoke runs (full build is the
default and takes ~1 min)."""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from factroute.utils.config import load_config, resolve_paths, path_for  # noqa: E402
from factroute.data.mimic_cxr import load_source  # noqa: E402
from factroute.data.manifests import write_manifests  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None,
                    help="per-split study limit (smoke only)")
    ap.add_argument("--out", default="data/processed/mimic_cxr")
    args = ap.parse_args()

    cfg = resolve_paths(load_config("configs/datasets/mimic_cxr.yaml"))
    root = path_for(cfg, cfg["data"]["root_key"])
    print(f"[prepare] loading {root}/annotation.json ...")
    entries = load_source(root)
    if args.limit:
        by_split = {}
        for e in entries:
            by_split.setdefault(e.split, []).append(e)
        entries = []
        for split, items in by_split.items():
            entries.extend(items[:args.limit])
        print(f"[prepare] SMOKE build: {args.limit}/split")
    paths, audit, stats = write_manifests(entries, args.out)
    print(f"[prepare] wrote {len(entries)} studies -> {args.out}")
    print(f"[prepare] split audit: patient_disjoint={audit['patient_disjoint']} "
          f"n_studies={audit['n_studies']}")
    if not audit["patient_disjoint"]:
        print("[prepare] PROBLEMS:", audit["problems"])
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
