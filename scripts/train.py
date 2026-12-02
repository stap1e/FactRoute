#!/usr/bin/env python3
"""Train a baseline: B1 report SFT, B2 report SFT + generative fact QA, B6
text-only, B7 fact QA only (task D).

-c config; --overfit N restricts to N studies (Phase-1 smoke: the loss MUST
drop — a plumbing test, not research evidence); --limit N trains on the first
N studies; --resume ckpt_dir continues a run from a saved checkpoint
(weights, optimizer, scheduler, RNG and data position).

B2 is INTERLEAVED: every report instance plus `fact_qa.per_report` fact-QA
instances per report (class-balanced over YES / NO / UNCERTAIN as far as the
eligible labels allow, capped per study, sampled from the seed) go through the
SAME language-model token loss and the verified single-task Trainer. Exposure
is therefore on record (run_meta.json: instance counts per task and per
answer) and B7 uses the same QA sample without the report instances.

Counterfactual arms (task F) declare `streams:` — report + fact_qa + rank_cf
(matched / random / shuffled pairs) with per-stream weights; the ranking and
alignment batches go through training.objectives.

B4 (tasks [report, verify]) interleaves generative verification instances
whose targets the label sources justify (data.verification), balanced by
(statement, verdict) stratum. B3 / B5 use `streams:` (align, verify).
  * training without LoRA: full fine-tuning of the 4.3B backbone is not part
    of the protocol.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) or ".")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from _gpu_pin import pin_gpu_from_argv  # noqa: E402

pin_gpu_from_argv()

import torch  # noqa: E402

from factroute.utils.config import load_config, resolve_paths, path_for, output_dir, processed_dir  # noqa: E402
from factroute.utils.provenance import run_identity, write_json  # noqa: E402
from factroute.utils.reproducibility import set_seed  # noqa: E402
from factroute.data.manifests import load_manifest  # noqa: E402
from factroute.data.pair_builder import build_instances  # noqa: E402
from factroute.data import fact_qa as FQ  # noqa: E402
from factroute.data.task_dataset import TaskDataset, StreamDataset  # noqa: E402
from factroute.data.collator import TaskCollator, StreamCollator  # noqa: E402
from factroute.models.medgemma import MedGemmaBackbone  # noqa: E402
from factroute.training.trainer import Trainer  # noqa: E402

B2_TASKS = ["report", "fact_qa"]
B4_TASKS = ["report", "verify"]


def _report_source(cfg):
    """How the report targets are built: `report_source` of the config, or the
    `source` of the report stream (task E). None = the untouched text."""
    if cfg.get("report_source") is not None:
        return dict(cfg["report_source"])
    source = ((cfg.get("streams") or {}).get("report") or {}).get("source", "full")
    return {"arm": source} if source != "full" else None


def build_training_instances(cfg, entries, seed):
    """Training instances of the config + their exposure summary."""
    if cfg.get("streams") is not None:                 # counterfactual arms (task F)
        from factroute.data import streams as ST
        spec = dict(cfg["streams"])
        instances, summary = ST.compose_streams(entries, spec, seed)
        name = "+".join(k for k, on in spec.items() if on and k != "weights") or "streams"
        return name, instances, summary
    tasks = cfg.get("tasks")
    fcfg = dict(cfg.get("fact_qa") or {})
    per_report, cap = fcfg.get("per_report", 1.0), fcfg.get("max_per_study", 2)
    if tasks is not None:
        reports = build_instances(entries, "report_sft")
        if [str(t).lower() for t in tasks] == B2_TASKS:          # B2: generative fact QA
            instances, summary = FQ.interleave(reports, FQ.build_fact_qa_instances(entries),
                                               per_report=per_report, max_per_study=cap, seed=seed)
            return "report+fact_qa", instances, summary
        if [str(t).lower() for t in tasks] == B4_TASKS:          # B4: generative verification
            from factroute.data.verification import label_verification_instances, shortcut_audit
            vcfg = dict(cfg.get("verification") or {})
            instances, summary = FQ.interleave(
                reports, label_verification_instances(entries),
                per_report=vcfg.get("per_report", 1.0), max_per_study=vcfg.get("max_per_study", 2),
                seed=seed, key="stratum")
            return "report+verify", instances, {**summary, "text_shortcut_audit": shortcut_audit(
                [i for i in instances if i["task"] == "verification"])}
        raise SystemExit(
            f"tasks {tasks}: only {B2_TASKS} (B2) and {B4_TASKS} (B4) are implemented as task "
            "lists; alignment (B3) and the fixed-weight multitask run (B5) use `streams:`")
    task = cfg.get("task", "report_sft")
    if task == "fact_prediction":                 # B7: the same QA sample as B2, no reports
        qa = FQ.build_fact_qa_instances(entries)
        n = int(round(float(per_report) * len(entries)))
        import numpy as np
        instances, summary = FQ.sample_balanced(qa, n, np.random.default_rng(int(seed)),
                                                max_per_study=cap)
        return task, instances, summary
    return task, build_instances(entries, task), None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", required=True)
    ap.add_argument("--overfit", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--studies-file", default=None,
                    help="frozen study-subset manifest (JSONL from scripts/build_subset_manifest.py): "
                         "train on exactly these studies, in its order; its SHA-256 is verified and "
                         "recorded. Not combinable with --overfit / --limit")
    ap.add_argument("--resume", default=None, help="checkpoint dir (ckpt_latest / ckpt_final)")
    ap.add_argument("--allow-unaudited-spans", action="store_true",
                    help="M2 arm E only: permit token masking although the sentence evidence "
                         "rules are unaudited (plumbing check, never a scientific run)")
    ap.add_argument("-g", "--gpu", default=None)
    args = ap.parse_args()

    cfg = resolve_paths(load_config(args.config))
    if not (cfg.get("lora") or {}).get("enabled", False):
        raise SystemExit(
            f"{args.config} disables LoRA: full fine-tuning of the backbone is not part of "
            "the protocol (settings A/B/C are LoRA). Use scripts/evaluate.py for frozen models.")
    seed = int(cfg.get("seed", 2026))
    set_seed(seed)
    dataset = cfg["dataset"]
    split = "train"

    entries = load_manifest(processed_dir(cfg, dataset), split)
    subset = None
    if args.studies_file:
        from factroute.data import subsets as SB
        if args.overfit or args.limit:
            raise SystemExit("--studies-file cannot be combined with --overfit / --limit")
        rows, subset_sha = SB.read_manifest(args.studies_file)
        wrong = sorted({r["split"] for r in rows} - {split})
        if wrong:
            raise SystemExit(f"{args.studies_file} holds studies of splits {wrong}: training reads "
                             f"the '{split}' split only")
        by_id = {e.study_id: e for e in entries}
        missing = [r["study_id"] for r in rows if r["study_id"] not in by_id]
        if missing:
            raise SystemExit(f"{args.studies_file}: {len(missing)} studies are not in the {dataset} "
                             f"{split} manifest (first {missing[:3]})")
        if len({r["study_id"] for r in rows}) != len(rows):
            raise SystemExit(f"{args.studies_file}: duplicate study ids")
        entries = [by_id[r["study_id"]] for r in rows]          # the frozen order
        subset = {"file": args.studies_file, "sha256": subset_sha, "n_studies": len(rows),
                  "n_patients": len({r["patient_id"] for r in rows})}
        print(f"[train] frozen subset {os.path.basename(args.studies_file)}: {len(rows)} studies "
              f"from {subset['n_patients']} patients, sha256 {subset_sha}")
    elif args.overfit:
        entries = entries[:args.overfit]
    elif args.limit:
        entries = entries[:args.limit]
    task, instances, sampling = build_training_instances(cfg, entries, seed)
    if not instances:
        raise SystemExit(f"no '{task}' instances for {dataset}/{split}")
    exposure = FQ.exposure_report(instances)
    print(f"[train] {task}: {exposure['n_instances']} instances from {len(entries)} studies "
          f"{exposure['by_task']} QA answers {exposure['fact_qa_by_answer']}")

    lora_cfg = dict(cfg.get("lora") or {})
    lora_cfg.pop("enabled", None)
    tcfg = dict(cfg["training"])
    if args.overfit:                       # smoke: tiny batches, fast signal
        tcfg["gradient_accumulation_steps"] = 1
        tcfg["per_device_batch_size"] = 1
        tcfg["epochs"] = max(tcfg.get("epochs", 3), 3)
    backbone = MedGemmaBackbone(
        model_dir=path_for(cfg, cfg["model_cfg"]["name_key"]),
        torch_dtype=cfg["model_cfg"].get("torch_dtype", "bfloat16"),
        lora=lora_cfg,
        gradient_checkpointing=tcfg.get("gradient_checkpointing", True),
        sft_max_length=tcfg.get("sft_max_length", 896),
    )
    backbone.load(weight_mode="lora")          # a resume restores the adapter via load_checkpoint
    collator = TaskCollator(backbone.processor, tcfg.get("sft_max_length", 896))

    # M2 (task E): evidence-aware report targets. Every change is audited next to
    # the run; the token-masking arm stays BLOCKED without an explicit opt-in.
    report_source = _report_source(cfg)
    audit = []
    if report_source and str(report_source.get("arm", "A_raw")) != "A_raw":
        from factroute.data import evidence_filter as EF
        try:
            instances, audit = EF.apply_report_source(
                instances, report_source, {e.study_id: e for e in entries}, seed=seed,
                tokenizer=backbone.processor.tokenizer,
                allow_unaudited_spans=args.allow_unaudited_spans)
        except RuntimeError as err:                        # BLOCKED: no silent fallback
            raise SystemExit(str(err))
        print(f"[train] report source {report_source}: {EF.summarize_audit(audit)}")

    def with_target(inst):
        inst = dict(inst)
        inst["target_text"] = inst.get("reference") or inst.get("target")
        return inst

    # mixed streams: ranking items have their own objective (training.objectives)
    objectives, weights = {}, {}
    scfg = cfg.get("streams") or {}
    if any(i.get("kind") == "rank_cf" for i in instances):
        from factroute.training.objectives import rank_objective
        rcfg = dict(scfg.get("rank_cf") or {})
        objectives["rank_cf"] = lambda b: rank_objective(backbone, b, rcfg.get("margin", 1.0))
    if any(i.get("kind") == "align" for i in instances):
        from factroute.training.objectives import align_objective
        objectives["align"] = lambda b: align_objective(backbone, b)
    has_rank = bool(objectives)
    weights = dict(scfg.get("weights") or {})
    dataset_cls = StreamDataset if has_rank else TaskDataset
    collator = (StreamCollator(collator) if has_rank else collator)
    if has_rank and int(tcfg["per_device_batch_size"]) != 1:
        raise SystemExit("mixed streams need per_device_batch_size = 1 (a batch holds one "
                         "stream kind; streams mix through gradient accumulation)")
    ds = dataset_cls([with_target(i) for i in instances])
    run_id = f"seed{seed}" + ("_overfit" + str(args.overfit) if args.overfit else "") \
        + ("_limit" + str(args.limit) if args.limit and not args.overfit else "") \
        + ("_" + os.path.splitext(os.path.basename(args.studies_file))[0] if subset else "")
    out = output_dir(cfg, dataset, cfg.get("method", task), run_id)
    meta_path = os.path.join(out, "run_meta.json")
    if os.path.exists(meta_path) and not args.resume and not args.overfit:
        raise SystemExit(f"{out} already holds a run and --resume was not given; "
                         "refusing to overwrite it")
    if audit:
        from factroute.data.evidence_filter import summarize_audit
        write_json(os.path.join(out, "report_source_audit.json"),
                   {"source": report_source, "summary": summarize_audit(audit), "records": audit})

    trainer = Trainer(backbone, collator, ds, out, tcfg, seed=seed, resume_dir=args.resume,
                      stream_objectives=objectives, stream_weights=weights)
    n_params = sum(p.numel() for p in backbone.trainable_parameters())
    total = sum(p.numel() for p in backbone.model.parameters())
    meta = {
        **run_identity(args.config, cfg, cfg["repo_root"]),
        "dataset": dataset, "task": task, "split": split, "seed": seed,
        "method": cfg.get("method", task), "run_id": run_id,
        "overfit": args.overfit, "limit": args.limit, "resumed_from": args.resume,
        "studies_subset": subset,          # frozen patient-aware manifest (Phase 3A) or None
        "training_cfg": {k: tcfg[k] for k in sorted(tcfg) if k != "loss_weights"},
        "trainable_parameters": n_params, "total_parameters": total,
        "trainable_ratio": round(n_params / total, 6),
        "lora_setting": lora_cfg.get("setting", "A"), "lora_rank": lora_cfg.get("rank", 16),
        "sft_max_length": tcfg.get("sft_max_length", 896),
        "per_device_batch_size": tcfg["per_device_batch_size"],
        "gradient_accumulation_steps": tcfg["gradient_accumulation_steps"],
        "gradient_checkpointing": bool(tcfg.get("gradient_checkpointing", True)),
        "module_map": backbone.module_map,
        "train_studies": len(entries), "train_instances": len(instances),
        "exposure": exposure, "fact_qa_sampling": sampling,
        "report_source": ({"source": report_source, "summary": summarize_audit(audit)}
                          if audit else None),
        "loss_normalisation": "per instance: mean CE over its supervised tokens; an optimizer "
                              "step averages gradient_accumulation_steps instance losses",
        "trainable_feature_path": backbone.feature_path_trainable()[:3],
    }
    write_json(meta_path, meta)
    print(f"[train] trainable {n_params}/{total} ({100 * n_params / total:.3f}%) -> {out}")
    steps = trainer.fit()
    summary = json.load(open(os.path.join(out, "training_summary.json")))
    write_json(meta_path, {**meta, "optimizer_steps": steps,
                           "micro_batches": summary["micro_batches"],
                           "n_truncated": summary["n_truncated"]})
    print(f"[train] done: {steps} optimizer steps, {summary['n_truncated']} truncated "
          f"samples -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
