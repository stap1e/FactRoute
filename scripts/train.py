#!/usr/bin/env python3
"""Train a baseline (B1-B7 configs). -c config; --overfit N restricts to N
studies (Phase-1 smoke: the loss MUST drop — a plumbing test, not research
evidence); --resume ckpt_dir continues from a saved checkpoint."""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) or ".")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from _gpu_pin import pin_gpu_from_argv  # noqa: E402

pin_gpu_from_argv()

import torch  # noqa: E402

from factroute.utils.config import load_config, resolve_paths, path_for, output_dir  # noqa: E402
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
    ap.add_argument("--resume", default=None)
    ap.add_argument("-g", "--gpu", default=None)
    args = ap.parse_args()

    cfg = resolve_paths(load_config(args.config))
    seed = cfg.get("seed", 2026)
    set_seed(seed)
    dataset = cfg["dataset"]
    task = cfg.get("task", "report_sft")
    split = "train"

    entries = load_manifest(os.path.join("data/processed", dataset), split)
    if args.overfit:
        entries = entries[:args.overfit]
    elif args.limit:
        entries = entries[:args.limit]
    instances = build_instances(entries, task)
    print(f"[train] {len(instances)} '{task}' instances from {len(entries)} studies")

    lora_cfg = dict(cfg.get("lora") or {})
    lora_cfg.pop("enabled", None)
    backbone = MedGemmaBackbone(
        model_dir=path_for(cfg, cfg["model_cfg"]["name_key"]),
        torch_dtype=cfg["model_cfg"].get("torch_dtype", "bfloat16"),
        lora=lora_cfg if lora_cfg else None,
        gradient_checkpointing=cfg["training"].get("gradient_checkpointing", True),
        sft_max_length=cfg["training"].get("sft_max_length", 896),
    )
    backbone.load(weight_mode="lora" if (cfg.get("lora") or {}).get("enabled", False)
                  else "full")
    collator = TaskCollator(backbone.processor,
                            cfg["training"].get("sft_max_length", 896))

    def with_target(inst):
        inst = dict(inst)
        inst["target_text"] = inst.get("reference") or inst.get("target")
        return inst

    ds = TaskDataset([with_target(i) for i in instances])
    if args.overfit:                       # smoke: tiny batches, fast signal
        tcfg = dict(cfg["training"])
        tcfg["gradient_accumulation_steps"] = 1
        tcfg["per_device_batch_size"] = 1
        tcfg["epochs"] = max(tcfg.get("epochs", 3), 3)
    else:
        tcfg = cfg["training"]

    run_id = f"seed{seed}" + ("_overfit" + str(args.overfit) if args.overfit else "")
    out = output_dir(cfg, dataset, cfg.get("method", task), run_id)
    trainer = Trainer(backbone, collator, ds, out, tcfg, seed=seed,
                      resume_dir=args.resume)
    n_params = sum(p.numel() for p in backbone.trainable_parameters())
    total = sum(p.numel() for p in backbone.model.parameters())
    with open(os.path.join(out, "run_meta.json"), "w") as f:
        json.dump({"config": args.config, "dataset": dataset, "task": task,
                   "seed": seed, "overfit": args.overfit,
                   "trainable_parameters": n_params,
                   "total_parameters": total,
                   "trainable_ratio": round(n_params / total, 6),
                   "module_map": backbone.module_map,
                   "n_instances": len(instances)},
                  f, indent=1, default=str)
    print(f"[train] trainable {n_params}/{total} ({100 * n_params / total:.3f}%)")
    steps = trainer.fit()
    print(f"[train] done: {steps} optimizer steps -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
