#!/usr/bin/env python3
"""Extract facts (stored-label + report-mention extractors) with caching and
provenance -> outputs/facts/<dataset>_<split>.jsonl (spec §6.1 outputs feed
M1 evidence statistics and the verification task)."""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from factroute.utils.config import load_config, resolve_paths, path_for  # noqa: E402
from factroute.data.manifests import load_manifest  # noqa: E402
from factroute.data.fact_extractor import (  # noqa: E402
    ConditionFactExtractor, ReportMentionExtractor, extract_and_cache)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["mimic_cxr", "iu_xray"], default="mimic_cxr")
    ap.add_argument("--split", default="train")
    ap.add_argument("--limit", type=int, default=None, help="smoke only")
    ap.add_argument("--extractor", choices=["labels", "mentions", "both"],
                    default="both")
    args = ap.parse_args()

    cfg = resolve_paths(load_config(f"configs/datasets/{args.dataset}.yaml"))
    manifest_dir = os.path.join("data/processed", args.dataset)
    entries = load_manifest(manifest_dir, args.split)
    if args.limit:
        entries = entries[:args.limit]
    src = os.path.join(path_for(cfg, cfg["data"]["root_key"]),
                       cfg["data"]["annotation_file"])
    os.makedirs("outputs/facts", exist_ok=True)
    if args.extractor in ("labels", "both"):
        ex = ConditionFactExtractor(src)
        recs = extract_and_cache(entries, ex, f"outputs/facts/{args.dataset}_{args.split}_labels.jsonl")
        print(f"[facts] labels: {len(recs)} studies, "
              f"provenance={ex.provenance['extractor_name']}/{ex.provenance['extractor_version']}")
    if args.extractor in ("mentions", "both"):
        ex = ReportMentionExtractor()
        recs = extract_and_cache(entries, ex, f"outputs/facts/{args.dataset}_{args.split}_mentions.jsonl")
        print(f"[facts] mentions: {len(recs)} studies")
    return 0


if __name__ == "__main__":
    sys.exit(main())
