#!/usr/bin/env python3
"""Unified reproducible training entry point for FactRoute Phase 3B.

Supports all four Phase 3B experiment stages through independent configuration
switches (no dynamic routing, no RL, no MoE):
  * Stage A: B1-Clean / B1-RandomDrop multi-seed reproducibility
  * Stage B: B1-Extended (matched-step control), B2 (ordinary Fact QA),
             B2-Ctx (context-conditioned Fact QA)
  * Stage C: Frozen MedSigLIP probes (A1 Linear, A2 MLP, A3 Concept Query)
             and Visual LoRA + Concept Query (Setting C-VisOnly)
  * Stage D: 2x2 factorial (Visual OFF/ON x Context OFF/ON) in Setting C

Machine-specific host paths live ONLY in configs/paths.yaml (resolved via
output_root / processed_dir / path_for). Supports exact checkpoint resume,
periodic snapshots, fixed seeds, trainable/frozen parameter inventory,
per-objective loss logging, per-module gradient norms, peak GPU memory,
token/image accounting, and clean completion markers.
"""
import argparse
import hashlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from _gpu_pin import pin_gpu_from_argv  # noqa: E402

pin_gpu_from_argv()

import torch  # noqa: E402

from factroute.data import context_fact_qa as CFQ  # noqa: E402
from factroute.data import subsets as SB  # noqa: E402
from factroute.data.collator import Phase3BCollator, TaskCollator  # noqa: E402
from factroute.data.manifests import load_manifest  # noqa: E402
from factroute.data.task_dataset import TaskDataset  # noqa: E402
from factroute.models.medgemma import MedGemmaBackbone  # noqa: E402
from factroute.models.visual_head import build_visual_head, visual_head_summary  # noqa: E402
from factroute.training.phase3b_trainer import Phase3BTrainer  # noqa: E402
from factroute.utils.config import (  # noqa: E402
    load_config,
    output_dir,
    output_root,
    path_for,
    processed_dir,
    resolve_paths,
)
from factroute.utils.provenance import run_identity, write_json  # noqa: E402
from factroute.utils.reproducibility import set_seed  # noqa: E402


def _resolve_manifest_path(cfg, cli_path):
    if cli_path:
        return cli_path
    rel = cfg.get("studies_manifest_rel")
    if rel:
        return os.path.join(output_root(cfg), rel)
    return None


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _with_target_text(inst):
    row = dict(inst)
    if row.get("task") != "visual_only":
        row["target_text"] = row.get("reference") or row.get("target")
    return row


def main():
    ap = argparse.ArgumentParser(description="FactRoute Phase 3B unified training entry point")
    ap.add_argument("-c", "--config", required=True, help="YAML config path")
    ap.add_argument("--studies-file", default=None, help="Override frozen study subset JSONL")
    ap.add_argument("--seed", type=int, default=None, help="Override config seed")
    ap.add_argument("--limit", type=int, default=None, help="Cap studies (smoke test only)")
    ap.add_argument("--max-steps", type=int, default=None, help="Override max optimizer steps")
    ap.add_argument("--out-dir", default=None, help="Override output run directory")
    ap.add_argument("--resume", default=None, help="Resume checkpoint dir (ckpt_latest)")
    ap.add_argument("--overwrite", action="store_true", help="Allow overwriting smoke run dir")
    ap.add_argument("-g", "--gpu", default=None, help="Physical GPU index to pin")
    args = ap.parse_args()

    t_proc = time.time()
    cfg = resolve_paths(load_config(args.config))
    seed = int(args.seed if args.seed is not None else cfg.get("seed", 2026))
    set_seed(seed)

    dataset = cfg.get("dataset", "mimic_cxr")
    pdir = processed_dir(cfg, dataset)
    train_all = load_manifest(pdir, "train")
    val_all = load_manifest(pdir, "val")
    test_all = load_manifest(pdir, "test")
    heldout_patients = {e.patient_id for e in val_all} | {e.patient_id for e in test_all}

    manifest_path = _resolve_manifest_path(cfg, args.studies_file)
    subset_meta = None
    if manifest_path:
        rows, subset_sha = SB.read_manifest(manifest_path)
        wrong = sorted({r["split"] for r in rows} - {"train"})
        if wrong:
            raise SystemExit(f"{manifest_path} contains non-train splits {wrong}")
        by_id = {e.study_id: e for e in train_all}
        missing = [r["study_id"] for r in rows if r["study_id"] not in by_id]
        if missing:
            raise SystemExit(f"{manifest_path}: {len(missing)} study IDs missing from train manifest")
        if len({r["study_id"] for r in rows}) != len(rows):
            raise SystemExit(f"{manifest_path}: duplicate study IDs")
        entries = [by_id[r["study_id"]] for r in rows]
        subset_meta = {
            "manifest_basename": os.path.basename(manifest_path),
            "sha256": subset_sha,
            "n_studies": len(entries),
            "n_patients": len({e.patient_id for e in entries}),
        }
    else:
        entries = list(train_all)

    if args.limit is not None:
        entries = entries[:int(args.limit)]

    # Verify zero patient overlap with val/test before building any supervision.
    train_patients = {e.patient_id for e in entries}
    leaked = train_patients & heldout_patients
    if leaked:
        raise SystemExit(f"PATIENT LEAKAGE DETECTED: {len(leaked)} train patients in val/test")

    # Verify all referenced images exist on disk before allocating GPU memory.
    missing_imgs = [p for e in entries for p in e.image_paths if not os.path.exists(p)]
    if missing_imgs:
        raise SystemExit(f"{len(missing_imgs)} training images missing on disk (first: {missing_imgs[0]})")

    # Compute train-only visual class statistics.
    vcfg = dict(cfg.get("visual") or {})
    vis_stats = CFQ.compute_train_visual_class_stats(
        entries,
        min_pos_weight=float(vcfg.get("min_pos_weight", 0.25)),
        max_pos_weight=float(vcfg.get("max_pos_weight", 10.0)),
    )
    active_class_mask = vis_stats["active_class_mask"]
    use_pos_weight = bool(vcfg.get("use_pos_weight", True))
    pos_weight = vis_stats["pos_weight"] if use_pos_weight else None

    # Build deterministic training instances.
    instances, inst_summary = CFQ.build_phase3b_instances(
        entries, cfg, seed=seed, active_class_mask=active_class_mask
    )
    if not instances:
        raise SystemExit("no training instances constructed for config")

    # Enforce strict context leakage audit whenever context_fact_qa is active.
    obj_cfg = dict(cfg.get("objectives") or {"report": 1.0})
    ctx_audit = None
    if float(obj_cfg.get("context_fact", 0.0)) > 0:
        ctx_insts = [i for i in instances if i.get("task") == CFQ.CONTEXT_TASK]
        ctx_audit = CFQ.audit_context_leakage(ctx_insts, heldout_patient_ids=heldout_patients)
        if not ctx_audit["passed"]:
            raise SystemExit(f"context leakage audit FAILED: {json.dumps(ctx_audit, indent=2)}")

    # Output directory & anti-overwrite protection.
    exp_name = cfg.get("experiment_name") or cfg.get("method", "phase3b_run")
    run_id = f"seed{seed}" + (f"_limit{args.limit}" if args.limit else "")
    out = args.out_dir or output_dir(cfg, "phase3b", "runs", exp_name, run_id)
    meta_path = os.path.join(out, "run_meta.json")
    done_path = os.path.join(out, "run.done.json")
    if os.path.exists(meta_path) and not args.resume and not args.overwrite:
        raise SystemExit(f"{out} already exists and --resume/--overwrite not set; refusing to overwrite")

    # Load MedGemma backbone with verified adaptation setting.
    lora_cfg = dict(cfg.get("lora") or {})
    lora_enabled = bool(lora_cfg.pop("enabled", True))
    tcfg = dict(cfg["training"])
    if args.max_steps is not None:
        tcfg["max_steps"] = int(args.max_steps)

    backbone = MedGemmaBackbone(
        model_dir=path_for(cfg, cfg["model_cfg"]["name_key"]),
        torch_dtype=cfg["model_cfg"].get("torch_dtype", "bfloat16"),
        attn_implementation=cfg["model_cfg"].get("attn_implementation", "sdpa"),
        lora=lora_cfg if lora_enabled else None,
        gradient_checkpointing=bool(tcfg.get("gradient_checkpointing", True)) and lora_enabled,
        sft_max_length=int(tcfg.get("sft_max_length", 896)),
    )
    backbone.load(weight_mode="lora" if lora_enabled else "frozen")

    # Optional visual concept prediction head (Algorithm A).
    visual_head = None
    vis_head_meta = None
    if float(obj_cfg.get("visual", 0.0)) > 0:
        feat_src = str(vcfg.get("feature_source", "vision"))
        in_dim = backbone.vision_feature_dim(feat_src)
        visual_head = build_visual_head(
            head_type=vcfg.get("head_type", "concept_query"),
            in_dim=in_dim,
            hidden_dim=int(vcfg.get("hidden_dim", 512)),
            query_dim=int(vcfg.get("query_dim", 256)),
            num_heads=int(vcfg.get("num_heads", 8)),
            dropout=float(vcfg.get("dropout", 0.1)),
            use_layernorm=bool(vcfg.get("use_layernorm", False)),
        )
        vis_head_meta = visual_head_summary(visual_head)

    task_collator = TaskCollator(backbone.processor, int(tcfg.get("sft_max_length", 896)))
    collator = Phase3BCollator(task_collator)
    ds = TaskDataset([_with_target_text(i) for i in instances])

    trainer = Phase3BTrainer(
        backbone=backbone,
        collator=collator,
        train_dataset=ds,
        out_dir=out,
        training_cfg=tcfg,
        objectives_cfg=obj_cfg,
        visual_head=visual_head,
        visual_cfg=vcfg,
        pos_weight=pos_weight,
        active_class_mask=active_class_mask,
        seed=seed,
        resume_dir=args.resume,
    )

    param_inv = backbone.parameter_inventory(visual_head=trainer.visual_head)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    os.makedirs(out, exist_ok=True)
    write_json(os.path.join(out, "visual_class_stats.json"), vis_stats)
    if ctx_audit is not None:
        write_json(os.path.join(out, "context_leakage_audit.json"), ctx_audit)

    meta = {
        **run_identity(args.config, cfg, cfg["repo_root"]),
        "config_file_sha256": _sha256_file(args.config),
        "experiment_name": exp_name,
        "run_id": run_id,
        "dataset": dataset,
        "seed": seed,
        "limit": args.limit,
        "resumed_from": args.resume,
        "gpu_device": gpu_name,
        "studies_subset": subset_meta,
        "lora_enabled": lora_enabled,
        "lora_cfg": lora_cfg if lora_enabled else None,
        "objectives": obj_cfg,
        "visual_cfg": vcfg if float(obj_cfg.get("visual", 0.0)) > 0 else None,
        "visual_head": vis_head_meta,
        "training_cfg": {k: tcfg[k] for k in sorted(tcfg)},
        "module_map": backbone.module_map,
        "parameter_inventory": {
            k: v for k, v in param_inv.items() if k != "trainable_parameter_names"
        },
        "n_trainable_tensors": len(param_inv["trainable_parameter_names"]),
        "param_groups": trainer.param_groups_info,
        "instance_summary": inst_summary,
        "train_studies": len(entries),
        "train_patients": len(train_patients),
        "heldout_patient_overlap": 0,
    }
    write_json(meta_path, meta)
    write_json(
        os.path.join(out, "trainable_parameters.json"),
        {"trainable_parameter_names": param_inv["trainable_parameter_names"]},
    )

    print(
        f"[phase3b-train] {exp_name} ({run_id}) | trainable "
        f"{param_inv['trainable_parameters']:,}/{param_inv['total_parameters']:,} "
        f"({100 * param_inv['trainable_ratio']:.3f}%) | instances {len(instances)} "
        f"| target_steps {trainer.total_steps} -> {out}",
        flush=True,
    )

    start_step = trainer.global_step
    steps = trainer.fit()
    steps_this_run = max(steps - start_step, 1)
    summary = json.load(open(os.path.join(out, "training_summary.json")))
    wall_total = round(time.time() - t_proc, 2)
    final_meta = {
        **meta,
        "optimizer_steps": steps,
        "optimizer_steps_this_run": steps - start_step,
        "micro_batches": summary["micro_batches"],
        "n_truncated": summary["n_truncated"],
        "peak_gpu_mb": summary["peak_gpu_mb"],
        "wall_seconds_train": summary["wall_seconds"],
        "wall_seconds_total": wall_total,
        "gpu_hours_total": round(wall_total / 3600.0, 5),
        "sec_per_step": round(summary["wall_seconds"] / steps_this_run, 3),
        "exit_code": 0,
    }
    write_json(meta_path, final_meta)
    write_json(done_path, {
        "status": "COMPLETED",
        "experiment_name": exp_name,
        "run_id": run_id,
        "optimizer_steps": steps,
        "peak_gpu_mb": summary["peak_gpu_mb"],
        "gpu_hours_total": final_meta["gpu_hours_total"],
        "git_commit": meta.get("git_commit"),
        "config_file_sha256": meta["config_file_sha256"],
        "completed_at": time.strftime("%F %T"),
    })
    print(
        f"[phase3b-train] DONE {exp_name}: {steps} steps, "
        f"{final_meta['sec_per_step']} s/step, peak {summary['peak_gpu_mb']} MiB, "
        f"{final_meta['gpu_hours_total']:.4f} GPU-h -> {out}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
