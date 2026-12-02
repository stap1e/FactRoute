#!/usr/bin/env python3
"""Phase 3A evaluation driver: fixed-sheet fact scoring, teacher-forced report
loss, report generation with CheXbert, on ONE model state per process.

  sheet  build the validation evaluation sheet once (all studies of the split)
  run    score one checkpoint against the sheet, for all its studies or for a
         study subset (a frozen monitoring manifest)

Every component is looked up in the result cache by its complete key (sheet
hash, study filter, checkpoint identity, preprocessing, parameters, library
versions) before it is computed; a cache entry with other metadata is never
used. `--limit N` runs a bounded benchmark (the first N studies of the
selection) and prints the measured cost and its extrapolation.

Validation split only: the test split is refused. All outputs are PILOT_ONLY.
"""
import argparse
import hashlib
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

from factroute.utils.config import load_config, output_dir, path_for, processed_dir, resolve_paths  # noqa: E402
from factroute.utils.provenance import run_identity, write_json  # noqa: E402
from factroute.utils import result_cache as RC  # noqa: E402
from factroute.utils.jsonl import write_predictions  # noqa: E402
from factroute.data.manifests import load_manifest  # noqa: E402
from factroute.data import subsets as SB  # noqa: E402
from factroute.data.pair_builder import build_instances  # noqa: E402
from factroute.data.collator import TaskCollator  # noqa: E402
from factroute.models.medgemma import MedGemmaBackbone  # noqa: E402
from factroute.models.verifier import FACT_OPTIONS  # noqa: E402
from factroute.evaluation import monitor as MN  # noqa: E402
from factroute.evaluation import visual_dependency as VD  # noqa: E402
from factroute.evaluation import hallucination_taxonomy as HT  # noqa: E402
from factroute.evaluation.generation import generate_for_instances  # noqa: E402
from factroute.evaluation.nlg_metrics import nlg_metrics  # noqa: E402
from factroute.evaluation.fact_metrics import fact_metrics  # noqa: E402
from factroute.evaluation.clinical_metrics import CheXbertLabeler, binarised_prf  # noqa: E402

COMPONENTS = ("score", "report_loss", "generate", "clinical")
LABEL = "PILOT_ONLY"


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 5) if xs else None


def cmd_sheet(args, cfg):
    from factroute.data.manifests import load_manifest as _lm
    if args.split != "val":
        raise SystemExit("Phase 3A builds evaluation sheets for the validation split only")
    pool = _lm(processed_dir(cfg, args.dataset), args.split)
    conditions = tuple(args.conditions.split(",")) if args.conditions else MN.MONITOR_CONDITIONS
    t0 = time.time()
    sheet = MN.build_sheet(pool, pool, conditions=conditions, seed=args.seed)
    path = args.out or os.path.join(output_dir(cfg, "phase3a", "sheets"), f"{args.dataset}_{args.split}_sheet.json")
    sha = MN.save_sheet(sheet, path)
    m = sheet["meta"]
    per_cond = {}
    for r in sheet["rows"]:
        per_cond[r["condition"]] = per_cond.get(r["condition"], 0) + 1
    print(f"[sheet] {m['n_studies']} studies, {m['n_rows']} rows, {m['n_questions']} questions, "
          f"{m['matched_pairs_touching']} matched pairs touching, {time.time() - t0:.1f}s")
    print(f"[sheet] rows per condition: {per_cond}")
    print(f"[sheet] sha256 {sha} -> {path}")
    write_json(path + ".meta.json", {"label": LABEL, "sheet_sha256": sha, **m,
                                     **run_identity(f"configs/datasets/{args.dataset}.yaml", cfg, cfg["repo_root"])})
    return 0


def resolve_subset_studies(sheet_studies, by_id, subset_rows, split, studies_file, sha):
    """Filter sheet studies to a frozen subset manifest.

    Refuses any study absent from the split manifest (foreign/cross-split) or
    any study that has non-unknown labels yet is missing from the sheet. Valid
    split studies with zero non-unknown CheXpert labels legitimately have no
    sheet rows and are recorded explicitly while keeping the label-bearing
    subset aligned with the full sheet."""
    from factroute.data import label_semantics as LS
    want = {r["study_id"] for r in subset_rows}
    foreign = sorted(want - set(by_id))
    if foreign:
        raise SystemExit(f"{len(foreign)} studies of the subset are not in the {split} "
                         f"manifest (first {foreign[:3]})")
    sheet_set = set(sheet_studies)
    absent = sorted(want - sheet_set)
    unexpected = [s for s in absent
                  if any(l.polarity != LS.UNKNOWN for l in LS.labelled_cells(by_id[s]))]
    if unexpected:
        raise SystemExit(f"{len(unexpected)} labelled studies of the subset have no sheet rows "
                         f"(first {unexpected[:3]})")
    selected = [s for s in sheet_studies if s in want]
    subset = {"file": studies_file, "sha256": sha, "n_studies_manifest": len(subset_rows),
              "n_studies": len(selected), "n_zero_label_absent_from_sheet": len(absent),
              "zero_label_study_ids": absent}
    return selected, subset


def cmd_run(args, cfg):
    if args.sheet is None:
        raise SystemExit("--sheet is required")
    sheet, sheet_sha = MN.load_sheet(args.sheet)
    if sheet["meta"]["split"] != "val":
        raise SystemExit("Phase 3A evaluates the validation split only")
    pool = load_manifest(processed_dir(cfg, args.dataset), sheet["meta"]["split"])
    by_id = {e.study_id: e for e in pool}
    studies = sorted({r["study_id"] for r in sheet["rows"]})
    subset = None
    if args.studies_file:
        rows, sha = SB.read_manifest(args.studies_file)
        studies, subset = resolve_subset_studies(
            studies, by_id, rows, sheet["meta"]["split"], args.studies_file, sha)
        if subset["n_zero_label_absent_from_sheet"]:
            print(f"[run] note: {subset['n_zero_label_absent_from_sheet']} of "
                  f"{subset['n_studies_manifest']} subset studies have zero non-unknown labels "
                  f"(no sheet rows); evaluating the {len(studies)} label-bearing studies")
    if args.limit:
        studies = studies[:args.limit]
    rows = MN.filter_rows(sheet, studies)
    entries = [by_id[s] for s in studies]
    components = [c for c in args.components.split(",") if c]
    unknown = set(components) - set(COMPONENTS)
    if unknown:
        raise SystemExit(f"unknown components {sorted(unknown)}; choose from {COMPONENTS}")
    print(f"[run] label {args.label}: {len(studies)} studies, {len(rows)} sheet rows | components "
          f"{components} | adapter {args.adapter or 'none (pretrained model)'}")

    model_dir = path_for(cfg, "medgemma_dir")
    t_load = time.time()
    backbone = MedGemmaBackbone(model_dir=model_dir)
    backbone.load(weight_mode="frozen", adapter_path=args.adapter)
    load_s = time.time() - t_load
    ckpt = MN.checkpoint_identity(model_dir, args.adapter)
    prep = MN.preprocessing_config(backbone.processor)
    versions = MN.library_versions()
    cache_dir = args.cache_dir or os.path.join(path_for(cfg, "outputs_root"), "cache", "phase3a")
    out = output_dir(cfg, "phase3a", "eval", args.label)
    timing, cache, result = {"model_load_s": round(load_s, 1)}, {}, {"label": LABEL}
    result.update({"checkpoint": ckpt, "adapter": args.adapter, "sheet": args.sheet,
                   "sheet_sha256": sheet_sha, "n_studies": len(studies),
                   "n_patients": len({e.patient_id for e in entries}),
                   "subset": subset, "limit": args.limit, "conditions": sheet["meta"]["conditions"],
                   "library_versions": versions})
    if not args.base and not args.adapter and args.label != "base":
        print("[run] WARNING: no --adapter given: evaluating the pretrained model (pass --base to silence)")

    # ------------------------------------------------------------ fact scoring
    if "score" in components:
        key = MN.component_key(
            "score", sheet_sha, studies, ckpt, prep,
            {"method": "conditional sequence log-likelihood of the whole candidate answer; "
                       "probabilities = softmax over candidates",
             "candidates": list(FACT_OPTIONS), "batch_size": args.batch_score,
             "scorer": "MedGemmaBackbone.score_questions (one question per forward)"}, versions)
        records = None if args.no_cache else RC.read(cache_dir, key)
        t0 = time.time()
        if records is None:
            records = MN.score_rows(backbone, rows, batch_size=args.batch_score, log=print)
            timing["score_s"] = round(time.time() - t0, 1)
            if not args.no_cache:
                RC.write(cache_dir, key, records)
            cache["score"] = {"hit": False, "digest": RC.digest(key)}
        else:
            cache["score"] = {"hit": True, "digest": RC.digest(key)}
            timing["score_s"] = 0.0
        with open(os.path.join(out, "records.jsonl"), "w") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")
        result["n_records"] = len(records)
        result["m0"] = VD.summarize(MN.as_result(records, len(studies)))
        result["fact_calibration_correct_image"] = MN.fact_calibration(records)
        with open(os.path.join(out, "pairs.jsonl"), "w") as f:
            for p in MN.as_result(records, len(studies))["pairs"]:
                f.write(json.dumps(p) + "\n")
        print(f"[run] score: {len(records)} records in {timing['score_s']} s")

    collator = TaskCollator(backbone.processor, 896)
    # --------------------------------------------------- teacher-forced loss
    if "report_loss" in components:
        key = MN.component_key(
            "report_loss", sheet_sha, studies, ckpt, prep,
            {"max_length": 896, "instruction": "pair_builder.REPORT_INSTRUCTION",
             "images": "the study's own image(s)"}, versions)
        losses = None if args.no_cache else RC.read(cache_dir, key)
        t0 = time.time()
        if losses is None:
            losses = []
            for i, e in enumerate(entries):
                loss, n_tok = MN.teacher_forced_report_loss(backbone, collator, e, e.image_paths)
                losses.append({"study_id": e.study_id, "loss": loss, "sup_tokens": n_tok})
                if (i + 1) % 100 == 0 or i + 1 == len(entries):
                    print(f"[report_loss] {i + 1}/{len(entries)}, {(time.time() - t0) / (i + 1):.2f} s per study")
            timing["report_loss_s"] = round(time.time() - t0, 1)
            if not args.no_cache:
                RC.write(cache_dir, key, losses)
            cache["report_loss"] = {"hit": False, "digest": RC.digest(key)}
        else:
            cache["report_loss"] = {"hit": True, "digest": RC.digest(key)}
            timing["report_loss_s"] = 0.0
        with open(os.path.join(out, "report_losses.jsonl"), "w") as f:
            for r in losses:
                f.write(json.dumps(r) + "\n")
        tot = sum(r["sup_tokens"] for r in losses)
        result["report_loss"] = {"n_studies": len(losses), "mean_loss_per_instance": _mean([r["loss"] for r in losses]),
                                 "sup_tokens": tot,
                                 "token_weighted_loss": (sum(r["loss"] * r["sup_tokens"] for r in losses) / tot
                                                         if tot else None)}

    # ------------------------------------------------------------ generation
    if "generate" in components or "clinical" in components:
        instances = build_instances(entries, "report_sft")
        gkey = MN.component_key(
            "generate", sheet_sha, studies, ckpt, prep,
            {"max_new_tokens": args.max_new_tokens, "do_sample": False, "num_beams": 1,
             "batch_size": args.batch_gen, "eos": [1, 106], "instruction": "pair_builder.REPORT_INSTRUCTION",
             "images": "the study's own image(s)",
             "note": "greedy bf16 decoding is not batch-invariant; the batch size is part of the key"}, versions)
        gens = None if args.no_cache else RC.read(cache_dir, gkey)
        t0 = time.time()
        if gens is None:
            gens = generate_for_instances(backbone, instances, max_new_tokens=args.max_new_tokens,
                                          do_sample=False, num_beams=1, image_root="",
                                          batch_size=args.batch_gen, log=print)
            timing["generate_s"] = round(time.time() - t0, 1)
            if not args.no_cache:
                RC.write(cache_dir, gkey, gens)
            cache["generate"] = {"hit": False, "digest": RC.digest(gkey)}
        else:
            cache["generate"] = {"hit": True, "digest": RC.digest(gkey)}
            timing["generate_s"] = 0.0
        hyps = [g["prediction"] for g in gens]
        refs = [g["reference"] for g in gens]
        write_predictions(os.path.join(out, "predictions.jsonl"), [
            {"study_id": g["study_id"], "prediction": g["prediction"], "reference": g["reference"],
             "n_images": g["n_images"], "method": f"phase3a:{args.label}", "dataset": args.dataset,
             "split": "val"} for g in gens])
        result["generation"] = {"n": len(gens), "max_new_tokens": args.max_new_tokens,
                                "mean_words": _mean([len(h.split()) for h in hyps]),
                                "mean_reference_words": _mean([len(r.split()) for r in refs]),
                                "length_ratio": (_mean([len(h.split()) for h in hyps]) /
                                                 _mean([len(r.split()) for r in refs])
                                                 if _mean([len(r.split()) for r in refs]) else None),
                                "abstention_rate": _mean([int(VD.is_abstention(h)) for h in hyps]),
                                "nlg": nlg_metrics(hyps, refs), "fact_metrics": fact_metrics(hyps, refs),
                                "fact_metrics_note": "rule-parsed agreement with the reference report "
                                                     "(unaudited instrument), not image truth"}
        result["hallucination_taxonomy"] = HT.aggregate([HT.hallucination_taxonomy(h, e)
                                                          for h, e in zip(hyps, entries)])
        if "clinical" in components:
            pred_sha = hashlib.sha256("\n".join(hyps).encode()).hexdigest()
            ref_sha = hashlib.sha256("\n".join(refs).encode()).hexdigest()
            ckey = MN.component_key("clinical", sheet_sha, studies, {"labeler": "chexbert", "version": None},
                                    prep, {"predictions_sha256": pred_sha, "references_sha256": ref_sha,
                                           "device": "gpu" if backbone.device_name != "cpu" else "cpu",
                                           "label_batch_size": args.batch_label}, versions)
            clin = None if args.no_cache else RC.read(cache_dir, ckey)
            t0 = time.time()
            if clin is None:
                lab = CheXbertLabeler(path_for(cfg, "ckpt_zoo_dir"), device=backbone.device_name,
                                      batch_size=args.batch_label)
                pred = lab.label(hyps)
                ref = lab.label(refs)
                clin = [{"pred": list(map(int, p)), "ref": list(map(int, r))} for p, r in zip(pred, ref)]
                timing["clinical_s"] = round(time.time() - t0, 1)
                result["chexbert_provenance"] = lab.provenance
                if not args.no_cache:
                    RC.write(cache_dir, ckey, clin)
                cache["clinical"] = {"hit": False, "digest": RC.digest(ckey)}
            else:
                cache["clinical"] = {"hit": True, "digest": RC.digest(ckey)}
                timing["clinical_s"] = 0.0
            result["chexbert"] = binarised_prf(np.asarray([c["pred"] for c in clin], dtype=int),
                                                np.asarray([c["ref"] for c in clin], dtype=int))
            result["chexbert"]["note"] = "agreement with CheXbert labels of the reference report"

    if torch.cuda.is_available():
        timing["peak_gpu_mb"] = int(torch.cuda.max_memory_allocated() / 2 ** 20)
    result.update({"timing": timing, "cache": cache, "cache_dir": cache_dir,
                   **run_identity("configs/datasets/mimic_cxr.yaml", cfg, cfg["repo_root"])})
    if args.limit:                                   # bounded benchmark: extrapolate
        n = max(len(studies), 1)
        est = {k: round(v / n * 1151 / 3600, 3) for k, v in timing.items() if k.endswith("_s") and k != "model_load_s"}
        result["benchmark_estimate"] = {
            "n_studies_benchmarked": n, "seconds_per_study": {k: round(v / n, 3) for k, v in timing.items()
                                                               if k.endswith("_s") and k != "model_load_s"},
            "gpu_hours_for_1151_studies_excluding_model_load": est,
            "gpu_hours_for_1151_studies_total": round(sum(est.values()), 3) if est else None}
        print(f"[benchmark] {n} studies: " + ", ".join(f"{k} {v / n:.2f} s/study" for k, v in timing.items()
                                                       if k.endswith("_s") and k != "model_load_s"))
        print(f"[benchmark] estimated GPU-hours for 1,151 studies (model load excluded): {est}")
    write_json(os.path.join(out, "summary.json"), result)
    write_json(os.path.join(out, "run_meta.json"), {
        "label": LABEL, "experiment": "phase3a_monitor", "checkpoint": ckpt, "adapter": args.adapter,
        "sheet_sha256": sheet_sha, "subset": subset, "n_studies": len(studies), "components": components,
        "limit": args.limit, "timing": timing, "cache": cache})
    print(f"[run] -> {out}")
    s = result.get("m0", {}).get("conditions", {}).get(VD.CORRECT, {}).get("fact_accuracy", {})
    print(f"[run] correct-image fact accuracy {s.get('accuracy')} (n={s.get('n')}, majority "
          f"{s.get('majority_class_rate')})")
    if "chexbert" in result:
        print(f"[run] CheXbert macro F1 {result['chexbert']['macro_f1']} micro F1 {result['chexbert']['micro_f1']}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    ps = sub.add_parser("sheet")
    ps.add_argument("--dataset", default="mimic_cxr")
    ps.add_argument("--split", default="val")
    ps.add_argument("--conditions", default=None)
    ps.add_argument("--seed", type=int, default=2026)
    ps.add_argument("--out", default=None)
    pr = sub.add_parser("run")
    pr.add_argument("--dataset", default="mimic_cxr")
    pr.add_argument("--sheet", required=True)
    pr.add_argument("--studies-file", default=None, help="frozen monitoring-subset manifest")
    pr.add_argument("--adapter", default=None, help="adapter directory (omit for the pretrained model)")
    pr.add_argument("--base", action="store_true", help="state explicitly that the pretrained model is evaluated")
    pr.add_argument("--label", required=True, help="checkpoint label, e.g. step0000, step0313, step1250")
    pr.add_argument("--components", default="score,report_loss,generate,clinical")
    pr.add_argument("--limit", type=int, default=None, help="bounded benchmark on the first N studies")
    pr.add_argument("--no-cache", action="store_true")
    pr.add_argument("--cache-dir", default=None)
    pr.add_argument("--batch-score", type=int, default=12)
    pr.add_argument("--batch-gen", type=int, default=4)
    pr.add_argument("--max-new-tokens", type=int, default=256)
    pr.add_argument("--batch-label", type=int, default=32, help="CheXbert reports per forward")
    pr.add_argument("-g", "--gpu", default=None)
    args = ap.parse_args()
    cfg = resolve_paths(load_config(f"configs/datasets/{args.dataset}.yaml"))
    return cmd_sheet(args, cfg) if args.cmd == "sheet" else cmd_run(args, cfg)


if __name__ == "__main__":
    sys.exit(main())
