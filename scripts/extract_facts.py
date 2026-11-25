#!/usr/bin/env python3
"""Extract facts (stored-label + report-mention extractors) with a
provenance-validated cache
-> <outputs_root>/facts/<dataset>_<split>_{labels,mentions}.jsonl
(spec §6.1; outputs feed M1 evidence statistics and the verification task).

Test split: the data protocol blocks test usage for negative sampling, so
`--split test` with the mention extractor needs an explicit `--allow-test`
(evaluation-only use). Label facts on test are allowed (they only mirror the
stored labels).
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from factroute.utils.config import load_config, resolve_paths, path_for, output_dir, processed_dir  # noqa: E402
from factroute.data.manifests import load_manifest  # noqa: E402
from factroute.data.fact_extractor import (  # noqa: E402
    ConditionFactExtractor, ReportMentionExtractor, extract_and_cache)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["mimic_cxr", "iu_xray"], default="mimic_cxr")
    ap.add_argument("--split", default="train", choices=["train", "val", "test"])
    ap.add_argument("--limit", type=int, default=None, help="smoke only: first N studies")
    ap.add_argument("--extractor", choices=["labels", "mentions", "both"],
                    default="both")
    ap.add_argument("--allow-test", action="store_true",
                    help="permit mention extraction on the test split (evaluation only)")
    args = ap.parse_args()

    cfg = resolve_paths(load_config(f"configs/datasets/{args.dataset}.yaml"))
    manifest_dir = processed_dir(cfg, args.dataset)
    entries = load_manifest(manifest_dir, args.split)
    if args.limit:
        entries = entries[:args.limit]
    src = os.path.join(path_for(cfg, cfg["data"]["root_key"]), cfg["data"]["annotation_file"])
    sha_file = os.path.join(manifest_dir, "manifest.sha1")
    manifest_sha = open(sha_file).read().strip() if os.path.exists(sha_file) else None
    cache_key = {"manifest_sha1": manifest_sha, "split": args.split, "dataset": args.dataset}
    facts_dir = output_dir(cfg, "facts")
    kinds = {"labels": ConditionFactExtractor, "mentions": ReportMentionExtractor}
    todo = ["labels", "mentions"] if args.extractor == "both" else [args.extractor]
    if args.split == "test" and "mentions" in todo and not args.allow_test:
        raise SystemExit("mention facts on the test split feed negative sampling, which the data "
                         "protocol blocks on test; pass --allow-test for evaluation-only use")
    for kind in todo:
        ex = kinds[kind](src) if kind == "labels" else kinds[kind]()
        cache_path = os.path.join(facts_dir, f"{args.dataset}_{args.split}_{kind}.jsonl")
        recs, n_new = extract_and_cache(entries, ex, cache_path, cache_key=cache_key)
        print(f"[facts] {kind}: {len(recs)} studies cached ({n_new} new) -> {cache_path} | "
              f"provenance {ex.provenance['extractor_name']}/{ex.provenance['extractor_version']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
