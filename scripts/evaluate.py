#!/usr/bin/env python3
"""Evaluate a config (B0 zero-shot or any trained adapter): generation on the
test split + NLG/fact metrics (+ CheXbert clinical with --clinical).
Writes outputs/<dataset>/<method>/<seed>/<run_id>/ with an identity card,
predictions.jsonl (schema-checked), final_metrics.json, summary.md."""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) or ".")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from _gpu_pin import pin_gpu_from_argv  # noqa: E402

pin_gpu_from_argv()

from factroute.utils.config import load_config, resolve_paths, path_for, output_dir  # noqa: E402
from factroute.utils.reproducibility import set_seed  # noqa: E402
from factroute.utils.jsonl import write_predictions  # noqa: E402
from factroute.data.manifests import load_manifest  # noqa: E402
from factroute.data.pair_builder import build_instances  # noqa: E402
from factroute.models.medgemma import MedGemmaBackbone  # noqa: E402
from factroute.evaluation.generation import generate_for_instances  # noqa: E402
from factroute.evaluation.nlg_metrics import nlg_metrics  # noqa: E402
from factroute.evaluation.fact_metrics import fact_metrics  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--clinical", action="store_true",
                    help="add CheXbert micro/macro F1 (loads the labeler)")
    ap.add_argument("--adapter", default=None, help="override adapter dir")
    ap.add_argument("-g", "--gpu", default=None)
    args = ap.parse_args()

    cfg = resolve_paths(load_config(args.config))
    seed = cfg.get("seed", 2026)
    set_seed(seed)
    dataset = cfg["dataset"]
    entries = load_manifest(os.path.join("data/processed", dataset), args.split)
    if args.max_samples:
        entries = entries[:args.max_samples]
    task = "text_only" if cfg.get("method") == "b6_text_only" else "report_sft"
    instances = build_instances(entries, task)
    print(f"[eval] {len(instances)} instances on {dataset}/{args.split}")

    backbone = MedGemmaBackbone(
        model_dir=path_for(cfg, cfg["model_cfg"]["name_key"]),
        torch_dtype=cfg["model_cfg"].get("torch_dtype", "bfloat16"))
    adapter = args.adapter or cfg.get("adapter")
    backbone.load(weight_mode="frozen", adapter_path=adapter)

    g = cfg.get("generation", {})
    t0 = time.time()
    results = generate_for_instances(
        backbone, instances,
        max_new_tokens=g.get("max_new_tokens", 256),
        do_sample=g.get("do_sample", False),
        num_beams=g.get("num_beams", 1),
        image_root="")
    dt = time.time() - t0

    run_id = time.strftime("%Y%m%d-%H%M%S")
    out = output_dir(cfg, dataset, cfg.get("method", "eval"), f"seed{seed}", run_id)
    recs = [{"study_id": r["study_id"], "prediction": r["prediction"],
             "reference": r["reference"], "n_images": r["n_images"],
             "method": cfg.get("method", "eval"), "dataset": dataset,
             "split": args.split} for r in results]
    write_predictions(os.path.join(out, "predictions.jsonl"), recs)

    hyps = [r["prediction"] for r in results]
    refs = [r["reference"] for r in results]
    metrics = {"n": len(results), "seconds": round(dt, 1),
               "sec_per_report": round(dt / max(len(results), 1), 2)}
    metrics["nlg"] = nlg_metrics(hyps, refs)
    metrics["fact"] = fact_metrics(hyps, refs)
    if args.clinical:
        from factroute.evaluation.clinical_metrics import (
            CheXbertLabeler, binarised_prf)
        lab = CheXbertLabeler(path_for(cfg, "ckpt_zoo_dir"),
                              device="cuda" if backbone.device_name == "cuda:0"
                              and os.environ.get("CUDA_VISIBLE_DEVICES")
                              else backbone.device_name)
        pred = lab.label(hyps)
        ref = lab.label(refs)
        metrics["chexbert"] = binarised_prf(pred, ref)
        metrics["chexbert"]["provenance"] = lab.provenance

    with open(os.path.join(out, "final_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=1, ensure_ascii=False)
    with open(os.path.join(out, "run_meta.json"), "w") as f:
        json.dump({"config": args.config, "adapter": adapter, "seed": seed,
                   "dataset": dataset, "split": args.split, "run_id": run_id,
                   "max_samples": args.max_samples}, f, indent=1)
    with open(os.path.join(out, "summary.md"), "w") as f:
        f.write(f"# {cfg.get('method', 'eval')} · {dataset}/{args.split} · seed {seed}\n\n"
                f"- n = {metrics['n']} reports in {metrics['seconds']}s\n"
                f"- BLEU-4 {metrics['nlg']['bleu_4']} · ROUGE-L {metrics['nlg']['rouge_l']} "
                f"· METEOR {metrics['nlg']['meteor']} · CIDEr {metrics['nlg']['cider']}\n"
                f"- condition F1 {metrics['fact']['condition_f1']} · "
                f"omission {metrics['fact']['omission_rate']} · "
                f"unsupported {metrics['fact']['unsupported_fact_rate']}\n")
        if "chexbert" in metrics:
            f.write(f"- CheXbert macro F1 {metrics['chexbert']['macro_f1']} "
                    f"micro F1 {metrics['chexbert']['micro_f1']}\n")
    print(f"[eval] -> {out}")
    print(json.dumps({k: v for k, v in metrics.items() if k != "nlg"}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
