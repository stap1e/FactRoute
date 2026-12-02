#!/usr/bin/env python3
"""Phase 3A — CheXbert label-batch invariance on the ACTUAL reports of one
evaluation run (PILOT_ONLY). Reads predictions.jsonl of a `phase3a_monitor.py
run` output, labels the generated and the reference reports in chunks of
several sizes and compares every status with the largest batch that fits on
the card. One whole-set batch is tried first and its outcome recorded (the
configuration that ran out of memory next to the evaluated model).

Writes <outputs_root>/phase3a/metrics/chexbert_label_batch_invariance.json.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) or ".")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from _gpu_pin import pin_gpu_from_argv  # noqa: E402

pin_gpu_from_argv()

import numpy as np  # noqa: E402
import torch  # noqa: E402

from factroute.utils.config import load_config, output_root, path_for, resolve_paths  # noqa: E402
from factroute.utils.provenance import run_identity, write_json  # noqa: E402
from factroute.evaluation.clinical_metrics import CheXbertLabeler  # noqa: E402

LABEL = "PILOT_ONLY"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", required=True, help="phase3a/eval/<label> holding predictions.jsonl")
    ap.add_argument("--batch-sizes", default="128,64,32,16,8")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("-g", "--gpu", default=None)
    args = ap.parse_args()
    cfg = resolve_paths(load_config("configs/datasets/mimic_cxr.yaml"))
    with open(os.path.join(args.eval_dir, "predictions.jsonl")) as f:
        rows = [json.loads(l) for l in f if l.strip()]
    hyps = [r["prediction"] for r in rows]
    refs = [r["reference"] for r in rows]
    lab = CheXbertLabeler(path_for(cfg, "ckpt_zoo_dir"), device=args.device)
    out = {"label": LABEL, "eval_dir": args.eval_dir, "n_reports": len(rows),
           "max_words": {"generated": max(len(h.split()) for h in hyps), "reference": max(len(r.split()) for r in refs)},
           "batch_sizes_tried": [], "single_batch": None,
           "reference_batch_size": None, "mismatching_cells_vs_reference": {},
           **run_identity("configs/datasets/mimic_cxr.yaml", cfg, cfg["repo_root"])}
    statuses = {}
    for name, reports in (("generated", hyps), ("reference", refs)):
        try:
            lab.batch_size = len(reports)
            torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            statuses[name] = lab.label(reports)
            out["single_batch"] = {"n": len(reports), "fits": True,
                                   "peak_gpu_mb": int(torch.cuda.max_memory_allocated() / 2 ** 20),
                                   "seconds": round(time.time() - t0, 1)}
        except torch.OutOfMemoryError:
            out["single_batch"] = {"n": len(reports), "fits": False,
                                   "note": "one padded batch of the whole set does not fit on the card"}
            torch.cuda.empty_cache()
        sizes = [int(s) for s in args.batch_sizes.split(",")]
        reference = statuses.get(name)
        for bs in sizes:
            lab.batch_size = bs
            t0 = time.time()
            st = lab.label(reports)
            if reference is None:
                reference, out["reference_batch_size"] = st, bs
                out["mismatching_cells_vs_reference"][name] = {}
                continue
            out["mismatching_cells_vs_reference"].setdefault(name, {})[str(bs)] = int((st != reference).sum())
            out["batch_sizes_tried"].append({"reports": name, "batch_size": bs, "seconds": round(time.time() - t0, 1)})
        if out["single_batch"]["fits"]:
            out["mismatching_cells_vs_reference"][name]["whole_set_in_one_batch"] = int((reference != statuses[name]).sum())
    out["all_statuses_identical"] = all(v == 0 for d in out["mismatching_cells_vs_reference"].values() for v in d.values())
    out["chexbert_provenance"] = lab.provenance
    write_json(os.path.join(output_root(cfg), "phase3a", "metrics", "chexbert_label_batch_invariance.json"), out)
    print(json.dumps({k: out[k] for k in ("n_reports", "max_words", "single_batch", "reference_batch_size",
                                          "mismatching_cells_vs_reference", "all_statuses_identical")}, indent=1))
    return 0 if out["all_statuses_identical"] else 1


if __name__ == "__main__":
    sys.exit(main())
