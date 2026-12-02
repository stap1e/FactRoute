#!/usr/bin/env python3
"""Prepare the HUMAN audit sample of the rule parser (task H).

The rule parser and the keyword evidence rules decide what M1 measures, what
M2 removes and which statements the fact metrics read. They are unaudited
(PRESENT mentions P=0.56 / R=0.49 against the label sources; negation agreement
12 %). Before any scientific claim rests on them a qualified reviewer must
judge a stratified sample of ~100 mentions.

This script ONLY draws and exports that sample:
  * strata = parser polarity x mention status; ~N mentions in total, allocated
    proportionally, drawn from the seed;
  * every row carries the sentence, the parsed condition / polarity / status,
    the label-source state of that observation (a REFERENCE for the reviewer,
    not the answer) and EMPTY reviewer columns;
  * nothing is filled in: no simulated annotation, ever.

Output: <outputs_root>/parser_audit/parser_audit_sample_<seed>.csv + manifest.
`--score <csv>` computes parser precision / recall against the REVIEWER columns
once they are filled; an unfinished sheet is reported as PENDING, not scored.
"""
import argparse
import csv
import json
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from factroute.utils.config import load_config, resolve_paths, output_dir, processed_dir  # noqa: E402
from factroute.utils.provenance import run_identity, write_json  # noqa: E402
from factroute.data.manifests import load_manifest  # noqa: E402
from factroute.data import label_semantics as LS  # noqa: E402
from factroute.data.report_parser import parse_report, PARSER_VERSION  # noqa: E402

REVIEWER_COLUMNS = ["reviewer_polarity", "reviewer_mention_status", "reviewer_evidence_required",
                    "reviewer_span_ok", "reviewer_notes"]
VALID_POLARITY = ("present", "absent", "uncertain", "not_a_mention")
VALID_EVIDENCE = ("current_image", "prior_image", "clinical_context", "unknown")


def draw_sample(entries, n=100, seed=2026):
    """Stratified mention sample: parser polarity x mention status."""
    import numpy as np
    strata = defaultdict(list)
    for e in entries:
        mentions, _ = parse_report(e.report["findings"])
        for i, m in enumerate(mentions):
            strata[(m["polarity"], m["mention_status"])].append((e, i, m))
    total = sum(len(v) for v in strata.values())
    if total == 0:
        return [], {}
    rng = np.random.default_rng(int(seed))
    n = min(int(n), total)
    alloc = {k: round(n * len(v) / total) for k, v in strata.items()}
    rows, alloc_done = [], {}
    for k in sorted(strata, key=str):
        pool = strata[k]
        idx = sorted(rng.permutation(len(pool))[:alloc[k]].tolist())
        alloc_done[f"{k[0]}|{k[1]}"] = len(idx)
        for j in idx:
            e, i, m = pool[j]
            lab = LS.resolve_label(e, m["cond"])
            rows.append({
                "study_id": e.study_id, "split": e.split, "mention_index": i,
                "sentence": m["sentence"], "condition": m["cond"],
                "span_start": m["span"][0], "span_end": m["span"][1],
                "parser_polarity": m["polarity"], "parser_mention_status": m["mention_status"],
                "label_source_polarity": lab.polarity, "label_source_reason": lab.reason,
                "stratum": f"{k[0]}|{k[1]}", **{c: "" for c in REVIEWER_COLUMNS}})
    return rows, {"n_mentions_in_corpus": total, "n_sampled": len(rows),
                  "available_by_stratum": {f"{a}|{b}": len(v) for (a, b), v in strata.items()},
                  "sampled_by_stratum": alloc_done}


def score_sample(rows):
    """Parser vs reviewer over the filled rows; PENDING while the sheet is unfinished."""
    done = [r for r in rows if r.get("reviewer_polarity")]
    if len(done) < len(rows):
        return {"status": "PENDING", "n_rows": len(rows), "n_reviewed": len(done),
                "note": "the reviewer columns are not filled yet; nothing is scored"}
    bad = [r for r in done if r["reviewer_polarity"] not in VALID_POLARITY]
    if bad:
        raise SystemExit(f"{len(bad)} rows have a reviewer_polarity outside {VALID_POLARITY}")
    tp = fp = fn = 0
    per_polarity = defaultdict(Counter)
    for r in done:
        parsed = r["parser_polarity"]
        truth = r["reviewer_polarity"]
        key = "present" if parsed == "present" else "negation" if parsed == "absent" else "other"
        if truth == "not_a_mention":
            per_polarity[key]["FP"] += 1
            fp += 1
        elif truth == parsed:
            per_polarity[key]["TP"] += 1
            tp += 1
        else:
            per_polarity[key]["FP"] += 1
            fp += 1
    return {"status": "SCORED", "n_rows": len(rows),
            "parser_precision": round(tp / (tp + fp), 4) if tp + fp else None,
            "by_parser_output": {k: dict(v) for k, v in per_polarity.items()},
            "note": "precision of the parser's outputs against the reviewer; recall needs a "
                    "mention-annotated reference corpus (not this sample)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mimic_cxr")
    ap.add_argument("--split", default="train")
    ap.add_argument("--studies", type=int, default=4000, help="first N reports to draw from")
    ap.add_argument("--n", type=int, default=100, help="sample size (mentions)")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--score", default=None, help="a filled sample CSV to score")
    args = ap.parse_args()
    cfg = resolve_paths(load_config(f"configs/datasets/{args.dataset}.yaml"))
    out_dir = output_dir(cfg, "parser_audit")
    if args.score:
        with open(args.score, newline="") as f:
            result = score_sample(list(csv.DictReader(f)))
        write_json(os.path.join(out_dir, "parser_audit_score.json"), result)
        print(json.dumps(result, indent=1))
        return 0
    entries = load_manifest(processed_dir(cfg, args.dataset), args.split)[:args.studies]
    rows, info = draw_sample(entries, n=args.n, seed=args.seed)
    path = os.path.join(out_dir, f"parser_audit_sample_seed{args.seed}.csv")
    fields = ["study_id", "split", "mention_index", "sentence", "condition", "span_start",
              "span_end", "parser_polarity", "parser_mention_status", "label_source_polarity",
              "label_source_reason", "stratum"] + REVIEWER_COLUMNS
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    write_json(os.path.join(out_dir, f"parser_audit_sample_seed{args.seed}.json"),
               {"status": "PENDING HUMAN REVIEW", "parser_version": PARSER_VERSION,
                "instructions": {
                    "reviewer_polarity": f"one of {list(VALID_POLARITY)}",
                    "reviewer_mention_status": "mentioned | negated | not_a_mention",
                    "reviewer_evidence_required": f"one of {list(VALID_EVIDENCE)}: what a reader "
                                                   "would need to verify the statement",
                    "reviewer_span_ok": "yes | no (does the parsed span cover the finding?)",
                    "reviewer_notes": "free text"},
                "rule": "no simulated annotation: the reviewer columns leave this script empty",
                **info, **run_identity(f"configs/datasets/{args.dataset}.yaml", cfg, cfg["repo_root"])})
    print(f"[parser-audit] {len(rows)} mentions from {len(entries)} reports -> {path}")
    print(f"[parser-audit] strata: {info['sampled_by_stratum']}")
    print("[parser-audit] status: PENDING human review (score later with --score <csv>)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
