#!/usr/bin/env python3
"""Dataset audit: re-run the split audit on the built manifests, summarise
label distributions, multi-image studies, empty findings, and the M1 evidence
summary when fact files exist.
-> <outputs_root>/metrics/dataset_audit_<ds>.json
Exit code 1 when the splits are NOT patient-disjoint."""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from factroute.utils.config import load_config, resolve_paths, output_dir, output_root, processed_dir  # noqa: E402,E501
from factroute.utils.provenance import write_json  # noqa: E402
from factroute.data.manifests import (  # noqa: E402
    load_manifest, audit_splits, dataset_statistics)
from factroute.data.schemas import FactRecord, fact_source_distribution  # noqa: E402
from factroute.data.fact_extractor import read_fact_cache  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mimic_cxr")
    args = ap.parse_args()
    cfg = resolve_paths(load_config(f"configs/datasets/{args.dataset}.yaml"))
    d = processed_dir(cfg, args.dataset)
    entries = []
    for split in ("train", "val", "test"):
        p = os.path.join(d, f"{split}.jsonl")
        if os.path.exists(p):
            entries.extend(load_manifest(d, split))
    if not entries:
        print(f"[audit] no manifests under {d}; run prepare first")
        return 1
    out = {"dataset": args.dataset, "split_audit": audit_splits(entries),
           "statistics": dataset_statistics(entries)}
    for ff in sorted(glob.glob(os.path.join(output_root(cfg), "facts",
                                            f"{args.dataset}_*_*.jsonl"))):
        try:
            records = read_fact_cache(ff)          # refuses caches without provenance
        except FileNotFoundError as err:
            print(f"[audit] {os.path.basename(ff)}: {err}")
            continue
        facts = [FactRecord.from_dict(x) for r in records for x in r["facts"]]
        out[f"evidence_{os.path.basename(ff)}"] = {
            "n_studies": len(records),
            "n_facts": len(facts),
            "source_distribution": fact_source_distribution(facts),
        }
    dst = os.path.join(output_dir(cfg, "metrics"), f"dataset_audit_{args.dataset}.json")
    write_json(dst, out)
    print(json.dumps(out["split_audit"], indent=1))
    print(f"[audit] -> {dst}")
    if not out["split_audit"]["patient_disjoint"]:
        print("[audit] SPLITS ARE NOT PATIENT-DISJOINT:", out["split_audit"]["problems"])
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
