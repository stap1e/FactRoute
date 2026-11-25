#!/usr/bin/env python3
"""Train a single-task baseline (B1 / B6 / B7 configs).

-c config; --overfit N restricts to N studies (Phase-1 smoke: the loss MUST
drop — a plumbing test, not research evidence); --limit N trains on the first
N studies; --resume ckpt_dir continues a run from a saved checkpoint
(weights, optimizer, scheduler, RNG and data position).

Refuses, loudly, what v1 did silently (independent review):
  * configs with a `tasks:` list (B2–B5): v1 ignored the key and trained a
    plain report-SFT run stored under the multitask method's name;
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
from factroute.data.task_dataset import TaskDataset  # noqa: E402
from factroute.data.collator import TaskCollator  # noqa: E402
from factroute.models.medgemma import MedGemmaBackbone  # noqa: E402
from factroute.training.trainer import Trainer  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", required=True)
    ap.add_argument("--overfit", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--resume", default=None, help="checkpoint dir (ckpt_latest / ckpt_final)")
    ap.add_argument("-g", "--gpu", default=None)
    args = ap.parse_args()

    cfg = resolve_paths(load_config(args.config))
    if "tasks" in cfg:
        raise SystemExit(
            f"{args.config} declares multiple tasks {cfg['tasks']}: the multitask run path "
            "(datasets/collators for the fact and align heads) is not implemented. v1 would "
            "have trained plain report SFT under this method's name.")
    if not (cfg.get("lora") or {}).get("enabled", False):
        raise SystemExit(
            f"{args.config} disables LoRA: full fine-tuning of the backbone is not part of "
            "the protocol (settings A/B/C are LoRA). Use scripts/evaluate.py for frozen models.")
    seed = int(cfg.get("seed", 2026))
    set_seed(seed)
    dataset = cfg["dataset"]
    task = cfg.get("task", "report_sft")
    split = "train"

    entries = load_manifest(processed_dir(cfg, dataset), split)
    if args.overfit:
        entries = entries[:args.overfit]
    elif args.limit:
        entries = entries[:args.limit]
    instances = build_instances(entries, task)
    if not instances:
        raise SystemExit(f"no '{task}' instances for {dataset}/{split}")
    print(f"[train] {len(instances)} '{task}' instances from {len(entries)} studies")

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
    backbone.load(weight_mode="lora")
    collator = TaskCollator(backbone.processor, tcfg.get("sft_max_length", 896))

    def with_target(inst):
        inst = dict(inst)
        inst["target_text"] = inst.get("reference") or inst.get("target")
        return inst

    ds = TaskDataset([with_target(i) for i in instances])
    run_id = f"seed{seed}" + ("_overfit" + str(args.overfit) if args.overfit else "") \
        + ("_limit" + str(args.limit) if args.limit and not args.overfit else "")
    out = output_dir(cfg, dataset, cfg.get("method", task), run_id)
    meta_path = os.path.join(out, "run_meta.json")
    if os.path.exists(meta_path) and not args.resume and not args.overfit:
        raise SystemExit(f"{out} already holds a run and --resume was not given; "
                         "refusing to overwrite it")

    trainer = Trainer(backbone, collator, ds, out, tcfg, seed=seed, resume_dir=args.resume)
    n_params = sum(p.numel() for p in backbone.trainable_parameters())
    total = sum(p.numel() for p in backbone.model.parameters())
    meta = {
        **run_identity(args.config, cfg, cfg["repo_root"]),
        "dataset": dataset, "task": task, "split": split, "seed": seed,
        "method": cfg.get("method", task), "run_id": run_id,
        "overfit": args.overfit, "limit": args.limit, "resumed_from": args.resume,
        "trainable_parameters": n_params, "total_parameters": total,
        "trainable_ratio": round(n_params / total, 6),
        "lora_setting": lora_cfg.get("setting", "A"), "lora_rank": lora_cfg.get("rank", 16),
        "sft_max_length": tcfg.get("sft_max_length", 896),
        "per_device_batch_size": tcfg["per_device_batch_size"],
        "gradient_accumulation_steps": tcfg["gradient_accumulation_steps"],
        "gradient_checkpointing": bool(tcfg.get("gradient_checkpointing", True)),
        "module_map": backbone.module_map,
        "train_studies": len(entries), "train_instances": len(instances),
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
