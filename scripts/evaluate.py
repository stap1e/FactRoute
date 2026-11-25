#!/usr/bin/env python3
"""Evaluate a config (B0 zero-shot or a trained adapter).

report_sft / text_only : generation on the requested split + NLG / fact metrics
                        (+ CheXbert clinical metrics with --clinical)
fact_prediction (B7)   : constrained YES/NO/UNCERTAIN readout per condition
                        + judgement-level metrics

Writes <outputs_root>/<dataset>/<method>/<seed>/<run_id>/ with run_meta.json,
predictions.jsonl (schema-checked), final_metrics.json, summary.md.
Exit code 2 when a core metric (BLEU-4 / METEOR / ROUGE-L / CIDEr) is
unavailable: the run finished, but its numbers are incomplete.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) or ".")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from _gpu_pin import pin_gpu_from_argv  # noqa: E402

pin_gpu_from_argv()

from factroute.utils.config import load_config, resolve_paths, path_for, output_dir, processed_dir  # noqa: E402
from factroute.utils.provenance import run_identity, write_json  # noqa: E402
from factroute.utils.reproducibility import set_seed  # noqa: E402
from factroute.utils.jsonl import write_predictions  # noqa: E402
from factroute.data.manifests import load_manifest  # noqa: E402
from factroute.data.pair_builder import build_instances  # noqa: E402
from factroute.data.task_dataset import TaskDataset  # noqa: E402
from factroute.models.medgemma import MedGemmaBackbone  # noqa: E402
from factroute.evaluation.generation import generate_for_instances  # noqa: E402
from factroute.evaluation.nlg_metrics import nlg_metrics  # noqa: E402
from factroute.evaluation.fact_metrics import fact_metrics  # noqa: E402

CORE_NLG = ("bleu_4", "meteor", "rouge_l", "cider")


def fmt(d, key):
    v = d.get(key)
    return "N/A" if v is None else (f"{v:.4f}" if isinstance(v, float) else str(v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", required=True)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--clinical", action="store_true",
                    help="add CheXbert micro/macro F1 (loads the labeler)")
    ap.add_argument("--adapter", default=None, help="override adapter dir")
    ap.add_argument("--batch-size", type=int, default=4,
                    help="generation batch size: bf16 greedy decoding is not "
                         "batch-invariant, so it is part of the evaluation config")
    ap.add_argument("-g", "--gpu", default=None)
    args = ap.parse_args()

    cfg = resolve_paths(load_config(args.config))
    seed = int(cfg.get("seed", 2026))
    set_seed(seed)
    dataset = cfg["dataset"]
    task = cfg.get("task", "report_sft")
    entries = load_manifest(processed_dir(cfg, dataset), args.split)
    if args.max_samples:
        entries = entries[:args.max_samples]
    instances = build_instances(entries, task)
    if not instances:
        raise SystemExit(f"no '{task}' instances for {dataset}/{args.split}")
    print(f"[eval] {len(instances)} '{task}' instances on {dataset}/{args.split}")

    backbone = MedGemmaBackbone(
        model_dir=path_for(cfg, cfg["model_cfg"]["name_key"]),
        torch_dtype=cfg["model_cfg"].get("torch_dtype", "bfloat16"))
    adapter = args.adapter or cfg.get("adapter")
    backbone.load(weight_mode="frozen", adapter_path=adapter)

    g = cfg.get("generation", {})
    run_id = time.strftime("%Y%m%d-%H%M%S")
    out = output_dir(cfg, dataset, cfg.get("method", "eval"), f"seed{seed}", run_id)
    base = {"method": cfg.get("method", "eval"), "dataset": dataset, "split": args.split}
    t0 = time.time()
    if task == "fact_prediction":
        from factroute.evaluation.fact_prediction import (predict_for_instances,
                                                          fact_prediction_metrics)
        ds = TaskDataset(instances)
        results = predict_for_instances(backbone, [ds[i] for i in range(len(ds))])
        dt = time.time() - t0
        metrics = {"task": task, "n": len(results), "seconds": round(dt, 1),
                   "sec_per_instance": round(dt / max(len(results), 1), 3),
                   "fact_prediction": fact_prediction_metrics(results)}
        recs = [{"study_id": r["study_id"], "prediction": r["prediction"],
                 "reference": r["reference"], "condition": r["condition"],
                 "label_state": r["label_state"], **base} for r in results]
        incomplete = False
    else:
        results = generate_for_instances(
            backbone, instances,
            max_new_tokens=g.get("max_new_tokens", 256),
            do_sample=g.get("do_sample", False),
            num_beams=g.get("num_beams", 1),
            image_root="", batch_size=args.batch_size)
        dt = time.time() - t0
        metrics = {"task": task, "n": len(results), "seconds": round(dt, 1),
                   "sec_per_report": round(dt / max(len(results), 1), 2),
                   "generation": {"batch_size": args.batch_size, "do_sample": g.get("do_sample", False),
                                  "num_beams": g.get("num_beams", 1),
                                  "max_new_tokens": g.get("max_new_tokens", 256),
                                  "note": "greedy bf16 decoding is not batch-invariant; "
                                          "batch size is part of the evaluation config"}}
        recs = [{"study_id": r["study_id"], "prediction": r["prediction"],
                 "reference": r["reference"], "n_images": r["n_images"], **base}
                for r in results]
        metrics["nlg"] = nlg_metrics([r["prediction"] for r in results],
                                     [r["reference"] for r in results])
        metrics["fact"] = fact_metrics([r["prediction"] for r in results],
                                       [r["reference"] for r in results])
        incomplete = bool(metrics["nlg"]["unavailable"])
        if args.clinical:
            from factroute.evaluation.clinical_metrics import CheXbertLabeler, binarised_prf
            lab = CheXbertLabeler(path_for(cfg, "ckpt_zoo_dir"), device=backbone.device_name)
            pred = lab.label([r["prediction"] for r in results])
            ref = lab.label([r["reference"] for r in results])
            metrics["chexbert"] = binarised_prf(pred, ref)
            metrics["chexbert"]["provenance"] = lab.provenance

    write_predictions(os.path.join(out, "predictions.jsonl"), recs)
    write_json(os.path.join(out, "final_metrics.json"), metrics)
    write_json(os.path.join(out, "run_meta.json"), {
        **run_identity(args.config, cfg, cfg["repo_root"]), **base,
        "adapter": adapter, "seed": seed, "run_id": run_id, "max_samples": args.max_samples,
        "n_instances": len(instances), "incomplete_metrics": incomplete,
    })
    lines = [f"# {base['method']} · {dataset}/{args.split} · seed {seed} · task {task}", "",
             f"- n = {metrics['n']} in {metrics['seconds']}s"]
    if task == "fact_prediction":
        fp = metrics["fact_prediction"]
        lines += [f"- accuracy {fp['accuracy']} · macro-F1 {fp['macro_f1']} · "
                  f"majority-class rate {fp['majority_class_rate']}",
                  f"- per class: {fp['per_class']}"]
    else:
        nlg, fac = metrics["nlg"], metrics["fact"]
        lines += [f"- BLEU-4 {fmt(nlg, 'bleu_4')} · ROUGE-L {fmt(nlg, 'rouge_l')} · "
                  f"METEOR {fmt(nlg, 'meteor')} · CIDEr {fmt(nlg, 'cider')}",
                  f"- condition F1 {fac['condition_f1']} · positive F1 {fac['positive_f1']}",
                  f"- positive omission {fac['positive_omission_rate']} · unsupported positive "
                  f"{fac['unsupported_positive_rate']} · contradicted positive "
                  f"{fac['contradicted_positive_rate']}"]
        if "chexbert" in metrics:
            lines.append(f"- CheXbert macro F1 {metrics['chexbert']['macro_f1']} · "
                         f"micro F1 {metrics['chexbert']['micro_f1']}")
        if nlg["unavailable"]:
            lines.append(f"- UNAVAILABLE NLG metrics: {nlg['unavailable']}")
    lines.append("- agreement with the reference report / stored labels, not image truth")
    with open(os.path.join(out, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[eval] -> {out}")
    print("\n".join(lines[2:]))
    if incomplete:
        print(f"[eval] INCOMPLETE: NLG metrics unavailable {metrics['nlg']['unavailable']}")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
