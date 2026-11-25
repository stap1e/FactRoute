#!/usr/bin/env python3
"""Build IU X-Ray manifests: <processed_root>/iu_xray/{train,val,test}.jsonl
+ split_audit.json + dataset_statistics.json + manifest.sha1. Uses the public
Chen split from the source annotation (never re-splits); --limit N per split
for smoke runs.

Source facts (independent review): every IU study in this annotation carries
TWO images and a unique subject_id (2,955 studies / 2,955 patients).

Exit code 1 when the audit finds a patient overlap between splits."""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from factroute.utils.config import load_config, resolve_paths, path_for, processed_dir  # noqa: E402
from factroute.data.iu_xray import load_source  # noqa: E402
from factroute.data.manifests import write_manifests  # noqa: E402

DATASET = "iu_xray"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None,
                    help="per-split study limit (smoke only)")
    ap.add_argument("--out", default=None,
                    help="manifest directory (default: <processed_root>/iu_xray)")
    args = ap.parse_args()

    cfg = resolve_paths(load_config(f"configs/datasets/{DATASET}.yaml"))
    root = path_for(cfg, cfg["data"]["root_key"])
    out = args.out or processed_dir(cfg, DATASET)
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
    paths, audit, stats = write_manifests(entries, out)
    print(f"[prepare] wrote {len(entries)} studies -> {out}")
    print(f"[prepare] split audit: patient_disjoint={audit['patient_disjoint']} "
          f"n_studies={audit['n_studies']} n_multi_image_studies={audit['n_multi_image_studies']}")
    if not audit["patient_disjoint"]:
        print("[prepare] PROBLEMS:", audit["problems"])
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
