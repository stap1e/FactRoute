#!/usr/bin/env python3
"""Label-provenance and supervision-eligibility audit (task A).

Writes <outputs_root>/metrics/label_semantics_audit_<dataset>.json from the
manifests (no model, no GPU):

  * stored label domain per split;
  * how the stored labels agree with the explicit-negative source, and (MIMIC,
    when the official split table is on the host) whether the manifest split is
    the official record split;
  * per split and per observation: why each cell has the polarity it has, and
    which supervised targets (fact-QA YES/NO/UNCERTAIN, binary positive/negative)
    it may back (data.label_semantics.audit_entries);
  * `no_finding`: how often the labeler sets it next to another positive
    observation (it is reported, never derived as a complement);
  * --parser-audit N: the rule parser against the label sources on N train
    reports — PRESENT mentions vs positive labels and NEGATED mentions vs
    explicit negatives. This is an automatic instrument check, NOT the human
    audit that supervised use of the parser requires.

A dataset without an explicit-negative source has no eligible NO target; that
is reported, not worked around.
"""
import argparse
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from factroute.utils.config import load_config, resolve_paths, output_dir, processed_dir  # noqa: E402
from factroute.utils.provenance import run_identity, write_json  # noqa: E402
from factroute import constants as C  # noqa: E402
from factroute.data import label_sources as LS  # noqa: E402
from factroute.data import label_semantics as Sem  # noqa: E402
from factroute.data.manifests import load_manifest  # noqa: E402
from factroute.data.report_parser import parse_report, PARSER_VERSION  # noqa: E402


def parser_audit(entries):
    """Rule-parser mentions against the label sources, report level."""
    pos = Counter()
    neg = Counter()
    per_cond = {c: {"present": Counter(), "negated": Counter()} for c in C.CONDITIONS}
    for e in entries:
        mentions, _ = parse_report(e.report["findings"])
        parsed_pos = {m["cond"] for m in mentions if m["polarity"] == C.POLARITY_PRESENT}
        parsed_neg = {m["cond"] for m in mentions if m["polarity"] == C.POLARITY_ABSENT}
        for l in Sem.labelled_cells(e):
            ref_pos = l.polarity == Sem.POSITIVE
            ref_neg = l.polarity == Sem.NEGATIVE
            if ref_neg or l.entity in parsed_neg:          # negation is scored only where a source exists
                key = "TP" if ref_neg and l.entity in parsed_neg else \
                    ("FN" if ref_neg else "FP")
                neg[key] += 1
                per_cond[l.entity]["negated"][key] += 1
            if ref_pos or l.entity in parsed_pos:
                key = "TP" if ref_pos and l.entity in parsed_pos else \
                    ("FN" if ref_pos else "FP")
                pos[key] += 1
                per_cond[l.entity]["present"][key] += 1

    def prf(c):
        tp, fp, fn = (int(c.get(k, 0)) for k in ("TP", "FP", "FN"))
        p = tp / (tp + fp) if tp + fp else None
        r = tp / (tp + fn) if tp + fn else None
        return {"TP": tp, "FP": fp, "FN": fn,
                "precision": round(p, 4) if p is not None else None,
                "recall": round(r, 4) if r is not None else None}

    return {"n_reports": len(entries), "parser_version": PARSER_VERSION,
            "present_mentions_vs_positive_labels": prf(pos),
            "negated_mentions_vs_explicit_negatives": prf(neg),
            "n_explicit_negative_cells": sum(neg.values()) - neg["FP"],
            "per_condition": {c: {"present": prf(v["present"]), "negated": prf(v["negated"])}
                              for c, v in per_cond.items()},
            "note": "automatic check against the LABEL SOURCES (not image truth, not a human "
                    "audit); a NO target needs the explicit source, never this parser"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["mimic_cxr", "iu_xray"], default="mimic_cxr")
    ap.add_argument("--parser-audit", type=int, default=0,
                    help="score the rule parser on the first N train reports (0 = skip)")
    args = ap.parse_args()

    cfg = resolve_paths(load_config(f"configs/datasets/{args.dataset}.yaml"))
    manifest_dir = processed_dir(cfg, args.dataset)
    sha_file = os.path.join(manifest_dir, "manifest.sha1")
    entries = {s: load_manifest(manifest_dir, s) for s in ("train", "val", "test")}
    all_entries = [e for s in ("train", "val", "test") for e in entries[s]]

    report = {
        "dataset": args.dataset,
        "manifest_sha1": open(sha_file).read().strip() if os.path.exists(sha_file) else None,
        **run_identity(f"configs/datasets/{args.dataset}.yaml", cfg, cfg["repo_root"]),
        "stored_label_domain": {
            s: dict(sorted(Counter(str(v) for e in entries[s] for v in e.labels.values()).items()))
            for s in entries},
        "views": dict(Counter(v for e in all_entries for v in e.views)),
        "label_agreement_with_explicit_source": LS.label_agreement(all_entries),
        "split_provenance": None,
        "eligibility": Sem.audit_entries(all_entries),
        "human_audit_of_rule_parser": "PENDING — required before any parser-derived target",
    }
    official = cfg["resolved_paths"].get("mimic_official_dir")
    if args.dataset == "mimic_cxr" and official:
        split_file = os.path.join(official, LS.SPLIT_FILE)
        if os.path.exists(split_file):
            report["split_provenance"] = LS.split_provenance(
                all_entries, LS.load_official_split(split_file))
    if args.parser_audit:
        report["rule_parser_check"] = parser_audit(entries["train"][:args.parser_audit])

    path = os.path.join(output_dir(cfg, "metrics"), f"label_semantics_audit_{args.dataset}.json")
    write_json(path, report)
    for s in ("train", "val", "test"):
        el = report["eligibility"][s]
        print(f"[labels] {s}: {el['n_studies']} studies | cells {el['cells_by_reason']} | "
              f"fact-QA targets {el['fact_qa_targets']} | binary targets {el['binary_targets']}")
    agree = report["label_agreement_with_explicit_source"]
    print(f"[labels] explicit-negative source: {agree['n_studies_with_explicit_source']}/"
          f"{agree['n_studies']} studies, {agree['contradictions']} contradicting cells")
    if report["split_provenance"]:
        print(f"[labels] official split: all_match={report['split_provenance']['all_match']}")
    if "rule_parser_check" in report:
        pc = report["rule_parser_check"]
        print(f"[labels] rule parser on {pc['n_reports']} train reports: "
              f"{pc['present_mentions_vs_positive_labels']} | "
              f"{pc['negated_mentions_vs_explicit_negatives']}")
    print(f"[labels] -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
