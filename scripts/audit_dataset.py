#!/usr/bin/env python3
"""Dataset audit: re-run split audit on the built manifests, summarise label
distributions, multi-image studies, empty findings; also the M1 evidence
summary when fact files exist. -> outputs/metrics/dataset_audit_<ds>.json"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from factroute.data.manifests import (  # noqa: E402
    load_manifest, audit_splits, dataset_statistics)
from factroute.data.schemas import FactRecord, fact_source_distribution  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mimic_cxr")
    args = ap.parse_args()
    d = os.path.join("data/processed", args.dataset)
    entries = []
    for split in ("train", "val", "test"):
        p = os.path.join(d, f"{split}.jsonl")
        if os.path.exists(p):
            entries.extend(load_manifest(d, split))
    if not entries:
        print(f"[audit] no manifests under {d}; run prepare first")
        return 1
    out = {"split_audit": audit_splits(entries),
           "statistics": dataset_statistics(entries)}
    fact_files = sorted(glob.glob(f"outputs/facts/{args.dataset}_*_*.jsonl"))
    for ff in fact_files:
        facts = []
        with open(ff) as f:
            for line in f:
                if line.strip():
                    facts.extend(FactRecord.from_dict(x)
                                 for x in json.loads(line)["facts"])
        out[f"evidence_{os.path.basename(ff)}"] = {
            "n_facts": len(facts),
            "source_distribution": fact_source_distribution(facts),
        }
    os.makedirs("outputs/metrics", exist_ok=True)
    dst = f"outputs/metrics/dataset_audit_{args.dataset}.json"
    with open(dst, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out["split_audit"], indent=1))
    print(f"[audit] -> {dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
