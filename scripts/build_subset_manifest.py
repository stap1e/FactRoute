#!/usr/bin/env python3
"""Build a deterministic, patient-aware study subset of ONE official split
(Phase 3A): the pilot training population and the validation monitoring
subset. Writes <name>.jsonl, its sidecar meta (SHA-256, parent manifest,
algorithm, code state) and an audit JSON comparing the subset with the full
split. No model is loaded; validation or test statistics are never used to
build a TRAINING subset (each subset is drawn from its own split only).
"""
import argparse
import hashlib
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from factroute.utils.config import load_config, output_dir, processed_dir, resolve_paths  # noqa: E402
from factroute.utils.provenance import run_identity, write_json  # noqa: E402
from factroute.data.manifests import load_manifest  # noqa: E402
from factroute.data import subsets as SB  # noqa: E402


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 22), b""):
            h.update(c)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mimic_cxr")
    ap.add_argument("--split", required=True, choices=["train", "val", "test"])
    ap.add_argument("--target", type=int, required=True, help="number of eligible studies")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--name", required=True, help="file name without extension")
    ap.add_argument("--boot", type=int, default=200, help="patient-cluster bootstrap draws")
    ap.add_argument("--audit-only", action="store_true",
                    help="recompute the audit JSON of an existing frozen manifest (the manifest and its "
                         "hash are neither rewritten nor changed)")
    ap.add_argument("--parent-manifest", default=None,
                    help="restrict the eligible pool to the studies of another frozen subset manifest "
                         "(same split), e.g. a feature-extraction subset drawn from the pilot training "
                         "population")
    args = ap.parse_args()

    cfg = resolve_paths(load_config(f"configs/datasets/{args.dataset}.yaml"))
    if args.split == "test":
        raise SystemExit("no subset of the test split is built in Phase 3A (no test-split access)")
    pdir = processed_dir(cfg, args.dataset)
    parent_file = os.path.join(pdir, f"{args.split}.jsonl")
    t0 = time.time()
    full_entries = load_manifest(pdir, args.split)
    entries = full_entries
    parent = None
    if args.parent_manifest:
        rows, parent_sha = SB.read_manifest(args.parent_manifest)
        wrong = sorted({r["split"] for r in rows} - {args.split})
        if wrong:
            raise SystemExit(f"{args.parent_manifest} holds studies of splits {wrong}, not {args.split}")
        want = {r["study_id"] for r in rows}
        entries = [e for e in full_entries if e.study_id in want]
        parent = {"file": args.parent_manifest, "sha256": parent_sha, "n_studies": len(want)}
        print(f"[subset] parent subset {os.path.basename(args.parent_manifest)}: {len(entries)} studies "
              f"(sha256 {parent_sha})")
    print(f"[subset] {args.dataset}/{args.split}: {len(entries)} studies loaded in {time.time() - t0:.1f}s")
    sel = SB.select_entries(entries, args.target, seed=args.seed)
    chosen = [e for e in entries if e.study_id in set(sel["studies"])]
    new_rows = SB.manifest_rows(chosen, sel)
    out_dir = output_dir(cfg, "phase3a", "manifests")
    path = os.path.join(out_dir, f"{args.name}.jsonl")
    meta = {
        "label": "PILOT_ONLY", "name": args.name, "dataset": args.dataset, "split": args.split,
        "seed": args.seed, "target": args.target, "algorithm": sel["algorithm"],
        "n_patients": len(sel["patients"]), "n_studies": len(sel["studies"]),
        "eligible_studies_in_split": sel["n_eligible_studies"],
        "eligible_patients_in_split": sel["n_eligible_patients"],
        "not_eligible": sel["not_eligible"],
        "eligibility_rule": "findings text non-empty and every listed image file exists",
        "split_manifest": {"file": os.path.relpath(parent_file, start=cfg["repo_root"]) if parent_file.startswith(
            cfg["repo_root"]) else parent_file, "sha256": _sha256(parent_file),
            "n_studies": len(full_entries), "eligible_studies": sel["n_eligible_studies"]},
        "parent_subset": parent,
        **run_identity(f"configs/datasets/{args.dataset}.yaml", cfg, cfg["repo_root"]),
        "script_sha256": _sha256(os.path.abspath(__file__))}
    if args.audit_only:
        # the manifest body is never rewritten: the selection is re-run and must reproduce it
        rows, sha = SB.read_manifest(path)                     # verifies the hash + sidecar
        if rows != new_rows:
            raise SystemExit(f"{path}: the selection no longer reproduces the frozen manifest "
                             "(split manifest, seed, target or algorithm changed?)")
        print(f"[subset] {args.name}: frozen manifest reproduced ({len(rows)} studies from "
              f"{len(sel['patients'])} patients); body untouched, meta and audit refreshed")
        SB.refresh_meta(path, sha, {**meta, "mode": "audit-only refresh of an unchanged manifest"})
    else:
        if os.path.exists(path):
            raise SystemExit(f"{path} exists: a frozen subset is never overwritten (choose another --name)")
        sha = SB.write_manifest(path, new_rows, meta)
        print(f"[subset] {args.name}: {len(chosen)} studies from {len(sel['patients'])} patients -> {path}")
    print(f"[subset] sha256 {sha}")

    t1 = time.time()
    cmp = SB.compare_populations(entries, chosen, n_boot=args.boot, seed=args.seed)
    if parent:
        cmp["note"] = "comparison against the parent subset's population (the sampling population), " \
                      "which is itself a patient-aware sample of the split"
    audit = {"label": "PILOT_ONLY", "name": args.name, "manifest_sha256": sha, "parent_subset": parent,
             "subset": SB.audit_stats(chosen), "sampling_population": SB.audit_stats(entries),
             "full_split": SB.audit_stats(full_entries),
             "comparison": cmp, "seconds": round(time.time() - t1, 1),
             "git_commit": run_identity(f"configs/datasets/{args.dataset}.yaml", cfg, cfg["repo_root"])["git_commit"]}
    write_json(os.path.join(out_dir, f"{args.name}.audit.json"), audit)
    rows = cmp["per_statistic"]
    print(f"[subset] comparison vs the full {args.split} split ({args.boot} patient-cluster bootstrap draws):")
    print(f"  max |difference| over {len(rows)} statistics: {cmp['max_abs_difference']}; "
          f"full value outside the subset CI95 for {cmp['n_statistics_outside_ci95']} of them")
    for k in ("studies_per_patient", "pa_share", "mean_findings_words", "eligible_binary_cells_per_study",
              "positive_share::no_finding", "positive_share::pleural_effusion",
              "explicit_negative_share::pneumonia"):
        r = rows[k]
        print(f"  {k:42s} full {r['full']:<9} subset {r['subset']:<9} CI95 {r['subset_ci95']} diff {r['difference']}")
    print(f"[subset] audit -> {os.path.join(out_dir, args.name + '.audit.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
