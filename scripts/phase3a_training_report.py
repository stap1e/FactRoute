#!/usr/bin/env python3
"""Phase 3A training report of the B1 pilot (task E, CPU only, PILOT_ONLY):
reads run_meta.json, training_log.csv / .jsonl and training_summary.json of
the run and writes <outputs_root>/phase3a/metrics/training_report.json plus
figures (loss / learning rate, gradient norms, exposure per step, throughput)
from those files only.
"""
import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np  # noqa: E402

from factroute.utils.config import load_config, output_root, resolve_paths  # noqa: E402
from factroute.utils.provenance import write_json  # noqa: E402

LABEL = "PILOT_ONLY"
SNAPSHOTS = (313, 625, 938, 1250)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--expected-steps", type=int, default=1250)
    args = ap.parse_args()
    cfg = resolve_paths(load_config("configs/datasets/mimic_cxr.yaml"))
    run = args.run.rstrip("/")
    meta = json.load(open(os.path.join(run, "run_meta.json")))
    summ_path = os.path.join(run, "training_summary.json")
    finished = os.path.exists(summ_path)
    rows = list(csv.DictReader(open(os.path.join(run, "training_log.csv"))))
    for r in rows:
        for k in ("epoch", "step", "loss", "lr", "grad_norm", "peak_gpu_mb", "sup_tokens", "images", "elapsed_s"):
            r[k] = float(r[k]) if k in r and r[k] not in ("", None) else None
    events = []
    jl = os.path.join(run, "training_log.jsonl")
    if os.path.exists(jl):
        with open(jl) as f:
            events = [json.loads(l) for l in f if l.strip()]
    steps = [r["step"] for r in rows]
    losses = np.array([r["loss"] for r in rows])
    n = len(rows)
    out = {"label": LABEL, "run": run, "finished": finished,
           "run_meta": {k: meta.get(k) for k in ("git_commit", "method", "task", "seed", "train_studies",
                                                 "train_instances", "trainable_parameters", "total_parameters",
                                                 "trainable_ratio", "lora_setting", "lora_rank",
                                                 "gradient_accumulation_steps", "per_device_batch_size",
                                                 "sft_max_length", "gradient_checkpointing", "training_cfg",
                                                 "studies_subset", "optimizer_steps", "micro_batches",
                                                 "n_truncated", "config_file", "config_sha1",
                                                 "resolved_config_hash", "base_model_config_sha1",
                                                 "library_versions")},
           "steps_logged": n, "expected_steps": args.expected_steps,
           "all_steps_present": sorted(steps) == list(range(1, args.expected_steps + 1)),
           "snapshots": {str(s): os.path.isdir(os.path.join(run, f"ckpt_step{s}")) for s in SNAPSHOTS},
           "ckpt_final": os.path.isdir(os.path.join(run, "ckpt_final")),
           "ckpt_latest": os.path.isdir(os.path.join(run, "ckpt_latest"))}
    if n:
        w = 50
        def win(i):
            return losses[max(0, i - w):i + 1].mean()
        out["loss"] = {"first_step": losses[0], "step_50_mean_first50": float(losses[:50].mean()),
                       "mean_steps_251_300": float(losses[250:300].mean()) if n >= 300 else None,
                       "mean_steps_551_600": float(losses[550:600].mean()) if n >= 600 else None,
                       "mean_steps_876_925": float(losses[875:925].mean()) if n >= 925 else None,
                       "last_step": float(losses[-1]), "mean_last50": float(losses[-50:].mean()),
                       "min": float(losses.min()), "argmin_step": int(steps[int(losses.argmin())]),
                       "nonfinite": int((~np.isfinite(losses)).sum())}
        gn = np.array([r["grad_norm"] for r in rows])
        out["gradient_norm"] = {"mean": float(gn.mean()), "median": float(np.median(gn)), "max": float(gn.max()),
                                "argmax_step": int(steps[int(gn.argmax())]), "n_at_clip_limit(>=1.0)": int((gn >= 1.0).sum()),
                                "nonfinite": int((~np.isfinite(gn)).sum())}
        lr = np.array([r["lr"] for r in rows])
        out["learning_rate"] = {"first_step_multiplier_of_peak": float(lr[0] / lr.max()) if lr.max() else None,
                                "peak": float(lr.max()), "peak_step": int(steps[int(lr.argmax())]),
                                "last": float(lr[-1])}
        sup = np.array([r["sup_tokens"] for r in rows if r.get("sup_tokens") is not None])
        img = np.array([r["images"] for r in rows if r.get("images") is not None])
        out["exposure"] = {"supervised_tokens_total": int(sup.sum()) if len(sup) else None,
                           "supervised_tokens_per_step_mean": float(sup.mean()) if len(sup) else None,
                           "supervised_tokens_per_instance_mean": float(sup.sum() / img.sum()) if len(sup) and img.sum() else None,
                           "images_total": int(img.sum()) if len(img) else None,
                           "reports_total": int(img.sum()) if len(img) else None,
                           "instances_per_optimizer_step": meta.get("gradient_accumulation_steps")}
        el = np.array([r["elapsed_s"] for r in rows if r.get("elapsed_s") is not None])
        if len(el) >= 2:
            per_step = np.diff(el) / np.diff(np.array(steps[:len(el)]))
            out["throughput"] = {"seconds_per_step_median": float(np.median(per_step)),
                                 "seconds_per_step_p5_p95": [float(np.percentile(per_step, 5)), float(np.percentile(per_step, 95))],
                                 "seconds_per_instance_median": float(np.median(per_step) / 16),
                                 "instances_per_second_mean": float((steps[len(el) - 1] - steps[0]) * 16 / (el[-1] - el[0])),
                                 "seconds_since_process_start_at_last_log": float(el[-1]),
                                 "projected_seconds_for_expected_steps": float(np.median(per_step) * args.expected_steps),
                                 "note": "per step = 16 instances (one image each); elapsed_s counts from process start "
                                         "(model load included in the first interval)"}
        out["memory"] = {"peak_gpu_mb": max(int(r["peak_gpu_mb"]) for r in rows if r.get("peak_gpu_mb") is not None)}
        out["numerical_stability"] = {"nonfinite_losses": int((~np.isfinite(losses)).sum()),
                                      "nonfinite_gradient_norms": int((~np.isfinite(gn)).sum()),
                                      "skipped_batches": 0,
                                      "note": "the loop has no skip path: a non-finite loss raises and ends the run"}
        by_mod = [e for e in events if e.get("event") == "train_step" and e.get("grad_norms", {}).get("by_module")]
        if by_mod:
            out["gradient_norm_by_module_last"] = by_mod[-1]["grad_norms"]["by_module"]
    if finished:
        out["summary"] = json.load(open(summ_path))
    write_json(os.path.join(output_root(cfg), "phase3a", "metrics", "training_report.json"), out)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(4, 1, figsize=(9, 11), sharex=True)
    ax[0].plot(steps, losses, lw=0.6, color="0.6", label="loss per step")
    ax[0].plot(steps, [losses[max(0, i - 49):i + 1].mean() for i in range(n)], lw=1.6, label="mean of 50 steps")
    ax[0].set_ylabel("training loss (mean CE per instance)")
    ax[0].legend(fontsize=8)
    ax2 = ax[0].twinx()
    ax2.plot(steps, lr, color="tab:red", lw=0.8, alpha=0.7)
    ax2.set_ylabel("learning rate", color="tab:red")
    for s in SNAPSHOTS:
        for a in ax:
            a.axvline(s, color="0.8", lw=0.6, ls="--")
    ax[1].plot(steps, gn, lw=0.6)
    ax[1].set_ylabel("gradient norm (before clipping at 1.0)")
    ax[1].axhline(1.0, color="tab:red", lw=0.6, ls=":")
    ax[2].plot(steps[:len(sup)], sup, lw=0.6)
    ax[2].set_ylabel("supervised tokens per step")
    if "throughput" in out:
        per_step = np.diff(el) / np.diff(np.array(steps[:len(el)]))
        ax[3].plot(steps[1:len(el)], per_step, lw=0.6)
        ax[3].set_ylabel("seconds per optimizer step")
    ax[3].set_xlabel("optimizer step (1,250 = one epoch over 20,000 studies)")
    ax[0].set_title(f"B1 pilot training — {meta.get('train_instances')} studies, seed {meta.get('seed')}, "
                    f"git {meta.get('git_commit')}")
    fig.text(0.99, 0.004, "PILOT_ONLY — single seed, single run, 13.8 % of the training split", ha="right",
             fontsize=8, color="0.4")
    fdir = os.path.join(output_root(cfg), "phase3a", "figures")
    os.makedirs(fdir, exist_ok=True)
    fig.savefig(os.path.join(fdir, "fig0_training.png"), dpi=160, bbox_inches="tight")
    print(json.dumps({k: out.get(k) for k in ("finished", "steps_logged", "all_steps_present", "loss",
                                              "gradient_norm", "throughput", "exposure", "memory")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
