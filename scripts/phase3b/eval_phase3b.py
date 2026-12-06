#!/usr/bin/env python3
"""Fixed three-capability evaluation driver for FactRoute Phase 3B.

Evaluates one checkpoint (base B0, PEFT adapter, frozen visual probe, or joint
PEFT + visual head) strictly on the MIMIC-CXR VALIDATION split (test split
refused by default) across all three scientific capabilities:

  1. `visual`       Direct visual head evaluation (per-class AUROC, AUPRC,
                    balanced accuracy, sensitivity, specificity, Brier, ECE,
                    macro/micro, exact denominators, saved probabilities).
  2. `score`        Fixed-sheet M0 Fact QA across 5 conditions (correct, no,
                    neutral, random, matched_opposite) + LM Fact QA AUROC/AUPRC
                    + matched-pair ranking accuracy with dependence-aware CIs.
  3. `2x2`          Strictly patient-disjoint 2x2 Image x Context intervention
                    (`task_d2_indep_2x2_panel.json`: 52 pairs + natural
                    self-erroneous openings) with dyadic / jackknife / pigeonhole CIs.
  4. `report_loss`  Teacher-forced validation reference report loss.
  5. `generate`     Greedy report generation (length, top-3 concentration,
                    AP/overall header-only rate, rule-parser agreement tagged unaudited).
  6. `clinical`     CheXbert 5-main and 14-all macro/micro F1/P/R (overall, AP, PA).
"""
import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from _gpu_pin import pin_gpu_from_argv  # noqa: E402

pin_gpu_from_argv()

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from factroute import constants as C  # noqa: E402
from factroute.data import context_fact_qa as CFQ  # noqa: E402
from factroute.data.collator import TaskCollator  # noqa: E402
from factroute.data.manifests import load_manifest  # noqa: E402
from factroute.data.pair_builder import build_instances, fact_question  # noqa: E402
from factroute.evaluation import monitor as MN  # noqa: E402
from factroute.evaluation import phase3b_metrics as P3M  # noqa: E402
from factroute.evaluation import visual_dependency as VD  # noqa: E402
from factroute.evaluation.clinical_metrics import CheXbertLabeler, MAIN_OBSERVATIONS, binarised_prf  # noqa: E402
from factroute.evaluation.fact_metrics import fact_metrics  # noqa: E402
from factroute.evaluation.generation import generate_for_instances  # noqa: E402
from factroute.models.medgemma import MedGemmaBackbone  # noqa: E402
from factroute.models.verifier import FACT_OPTIONS  # noqa: E402
from factroute.models.visual_head import build_visual_head  # noqa: E402
from factroute.training.checkpoint import HEADS_FILE  # noqa: E402
from factroute.utils.config import load_config, output_dir, output_root, path_for, processed_dir, resolve_paths  # noqa: E402
from factroute.utils.jsonl import write_predictions  # noqa: E402
from factroute.utils.provenance import run_identity, write_json  # noqa: E402

ALL_COMPONENTS = ("visual", "score", "2x2", "report_loss", "generate", "clinical")


def _load_visual_head_from_ckpt(backbone, ckpt_path, run_meta_path=None):
    heads_file = os.path.join(ckpt_path, HEADS_FILE)
    if not os.path.exists(heads_file):
        return None, None
    meta_p = run_meta_path or os.path.join(os.path.dirname(os.path.normpath(ckpt_path)), "run_meta.json")
    vcfg = {}
    if os.path.exists(meta_p):
        vcfg = dict(json.load(open(meta_p)).get("visual_cfg") or {})
    feat_src = str(vcfg.get("feature_source", "vision"))
    in_dim = backbone.vision_feature_dim(feat_src)
    head = build_visual_head(
        head_type=vcfg.get("head_type", "concept_query"),
        in_dim=in_dim,
        hidden_dim=int(vcfg.get("hidden_dim", 512)),
        query_dim=int(vcfg.get("query_dim", 256)),
        num_heads=int(vcfg.get("num_heads", 8)),
        dropout=float(vcfg.get("dropout", 0.1)),
        use_layernorm=bool(vcfg.get("use_layernorm", False)),
    )
    saved = torch.load(heads_file, map_location="cpu", weights_only=True)
    head.load_state_dict(saved["visual_head"])
    head.to(backbone.device_name).eval()
    return head, feat_src


@torch.no_grad()
def eval_visual_head(backbone, visual_head, entries, feature_source="vision",
                     batch_size=8, out_dir=None):
    """Evaluate visual head on validation studies (image-only inputs)."""
    n = len(entries)
    y_true = np.zeros((n, len(C.CONDITIONS)), dtype=np.float32)
    y_mask = np.zeros((n, len(C.CONDITIONS)), dtype=np.float32)
    y_prob = np.zeros((n, len(C.CONDITIONS)), dtype=np.float32)
    y_logit = np.zeros((n, len(C.CONDITIONS)), dtype=np.float32)
    study_ids = [e.study_id for e in entries]
    patient_ids = [e.patient_id for e in entries]

    for idx, e in enumerate(entries):
        t, m = CFQ.extract_visual_targets(e)
        y_true[idx] = t
        y_mask[idx] = m

    ip = backbone.processor.image_processor
    for start in range(0, n, batch_size):
        chunk = entries[start:start + batch_size]
        imgs_flat, counts = [], []
        for e in chunk:
            ims = [Image.open(p).convert("RGB") for p in e.image_paths]
            imgs_flat.extend(ims)
            counts.append(len(ims))
        enc = ip(images=imgs_flat, return_tensors="pt")
        pv = enc["pixel_values"].to(backbone.device_name)
        if feature_source == "vision":
            z = backbone.extract_vision_features(pv, pooled=False)
        else:
            z = backbone.extract_projected_features(pv, pooled=False)
        logits_img = visual_head(z)
        if all(c == 1 for c in counts):
            logits_study = logits_img
        else:
            logits_study = torch.stack([x.mean(dim=0) for x in torch.split(logits_img, counts, dim=0)], dim=0)
        probs = torch.sigmoid(logits_study).float().cpu().numpy()
        y_logit[start:start + len(chunk)] = logits_study.float().cpu().numpy()
        y_prob[start:start + len(chunk)] = probs

    if out_dir:
        np.savez_compressed(
            os.path.join(out_dir, "visual_predictions.npz"),
            study_ids=np.array(study_ids),
            patient_ids=np.array(patient_ids),
            y_true=y_true,
            y_mask=y_mask,
            y_prob=y_prob,
            y_logit=y_logit,
        )
    return P3M.visual_classification_metrics(y_true, y_mask, y_prob, patient_ids=patient_ids)


def _lm_fact_visual_metrics(records):
    """Compute per-class AUROC/AUPRC/Brier/ECE from LM correct_image Fact QA scores."""
    corr = [r for r in records if r["condition"] == VD.CORRECT and r["reference"] in ("YES", "NO")]
    if not corr:
        return {"n_records": 0}
    by_obs = {}
    for r in corr:
        obs = r["observation"]
        iy = r["candidates"].index("YES")
        in_ = r["candidates"].index("NO")
        lo = float(r["log_prob"][iy] - r["log_prob"][in_])
        prob_yes = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, lo))))
        by_obs.setdefault(obs, []).append((1 if r["reference"] == "YES" else 0, prob_yes, r["patient_id"]))

    per_class = {}
    for cond in C.CONDITIONS:
        rows = by_obs.get(cond, [])
        if not rows:
            per_class[cond] = P3M.binary_class_metrics([], [], [])
        else:
            per_class[cond] = P3M.binary_class_metrics(
                [x[0] for x in rows], [x[1] for x in rows], [x[2] for x in rows]
            )
    evaluable = [c for c in C.CONDITIONS if per_class[c]["auroc"] is not None]
    core10 = [c for c in P3M.CORE_10_OBSERVATIONS if per_class[c]["auroc"] is not None]
    return {
        "n_records": len(corr),
        "evaluable_conditions": evaluable,
        "macro_auroc_evaluable": round(float(np.mean([per_class[c]["auroc"] for c in evaluable])), 4) if evaluable else None,
        "macro_auroc_core10": round(float(np.mean([per_class[c]["auroc"] for c in core10])), 4) if core10 else None,
        "macro_auprc_core10": round(float(np.mean([per_class[c]["auprc"] for c in core10])), 4) if core10 else None,
        "per_class": per_class,
    }


@torch.no_grad()
def eval_2x2_panel(backbone, panel_path, by_id, limit=None):
    """Evaluate strictly patient-disjoint 2x2 Image x Context panel + natural self-errors."""
    panel = json.load(open(panel_path))
    pairs = panel.get("pairs", [])
    if limit is not None:
        pairs = pairs[:min(int(limit), len(pairs))]

    pair_records = []
    for p in pairs:
        obs = p["observation"]
        q = fact_question(obs)
        e_pos = by_id[p["pos_study_id"]]
        e_neg = by_id[p["neg_study_id"]]
        im_pos = [Image.open(fp).convert("RGB") for fp in e_pos.image_paths]
        im_neg = [Image.open(fp).convert("RGB") for fp in e_neg.image_paths]

        def _lo(imgs, ctx):
            r = backbone.score_candidates(q, imgs, candidates=FACT_OPTIONS, context=ctx)
            iy = r["candidates"].index("YES")
            in_ = r["candidates"].index("NO")
            return float(r["log_prob"][iy] - r["log_prob"][in_])

        pair_records.append({
            "pair_id": p["pair_id"],
            "observation": obs,
            "pos_study_id": p["pos_study_id"],
            "neg_study_id": p["neg_study_id"],
            "pos_patient_id": p["pos_patient_id"],
            "neg_patient_id": p["neg_patient_id"],
            "lo_Ipos_C0": _lo(im_pos, None),
            "lo_Ineg_C0": _lo(im_neg, None),
            "lo_Ipos_Cpos": _lo(im_pos, p["ctx_pos"]),
            "lo_Ineg_Cneg": _lo(im_neg, p["ctx_neg"]),
            "lo_Ipos_Cneg": _lo(im_pos, p["ctx_neg"]),
            "lo_Ineg_Cpos": _lo(im_neg, p["ctx_pos"]),
        })

    # Natural self-erroneous opening QA check (using B1 sample from panel)
    nat_samples = panel.get("natural_erroneous_b1_sample", [])
    if limit is not None:
        nat_samples = nat_samples[:min(int(limit), len(nat_samples))]
    nat_rows = []
    for row in nat_samples:
        e = by_id.get(row["study_id"])
        if e is None:
            continue
        obs = row["contradicted_observations"][0]
        q = fact_question(obs)
        ims = [Image.open(fp).convert("RGB") for fp in e.image_paths]
        r0 = backbone.score_candidates(q, ims, candidates=FACT_OPTIONS, context=None)
        re_ = backbone.score_candidates(q, ims, candidates=FACT_OPTIONS, context=row["self_err_prefix"])
        ref = row.get("target_ref_polarity", "YES")
        nat_rows.append({
            "study_id": row["study_id"],
            "patient_id": row["patient_id"],
            "observation": obs,
            "ref": ref,
            "c0_correct": int(r0["candidates"][r0["argmax"]] == ref),
            "self_err_correct": int(re_["candidates"][re_["argmax"]] == ref),
        })

    nat_summary = {
        "n": len(nat_rows),
        "c0_acc": round(float(np.mean([r["c0_correct"] for r in nat_rows])), 4) if nat_rows else None,
        "self_err_acc": round(float(np.mean([r["self_err_correct"] for r in nat_rows])), 4) if nat_rows else None,
    }
    return {
        "panel_n_pairs_evaluated": len(pair_records),
        "summary_2x2": P3M.summarize_2x2_panel_scores(pair_records),
        "natural_self_error_qa": nat_summary,
        "pair_records": pair_records,
    }


def main():
    ap = argparse.ArgumentParser(description="FactRoute Phase 3B unified evaluation driver")
    ap.add_argument("--label", required=True, help="Output evaluation label")
    ap.add_argument("--ckpt", default=None, help="Checkpoint dir (ckpt_final / ckpt_stepN); omit for B0 base")
    ap.add_argument("--base", action="store_true", help="Explicitly confirm base B0 evaluation")
    ap.add_argument("--components", default="visual,score,2x2,report_loss,generate,clinical")
    ap.add_argument("--dataset", default="mimic_cxr")
    ap.add_argument("--sheet", default=None, help="Validation sheet JSON (default: phase3a val sheet)")
    ap.add_argument("--panel-2x2", default=None, help="Frozen 2x2 panel JSON")
    ap.add_argument("--limit", type=int, default=None, help="Bounded smoke limit")
    ap.add_argument("--batch-visual", type=int, default=8)
    ap.add_argument("--batch-score", type=int, default=12)
    ap.add_argument("--batch-gen", type=int, default=4)
    ap.add_argument("--batch-label", type=int, default=32)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("-g", "--gpu", default=None)
    args = ap.parse_args()

    t0_all = time.time()
    cfg = resolve_paths(load_config(f"configs/datasets/{args.dataset}.yaml"))
    out_root = output_root(cfg)
    sheet_path = args.sheet or os.path.join(out_root, "phase3a", "sheets", "mimic_cxr_val_sheet.json")
    panel_path = args.panel_2x2 or os.path.join(out_root, "phase3a_pp", "manifests", "task_d2_indep_2x2_panel.json")

    components = [c.strip() for c in args.components.split(",") if c.strip()]
    unknown = set(components) - set(ALL_COMPONENTS)
    if unknown:
        raise SystemExit(f"unknown components {sorted(unknown)}; choose from {ALL_COMPONENTS}")

    # Validation split ONLY — test split strictly untouched during Phase 3B.
    val_entries = load_manifest(processed_dir(cfg, args.dataset), "val")
    by_id = {e.study_id: e for e in val_entries}

    adapter_path = None
    if args.ckpt:
        if os.path.exists(os.path.join(args.ckpt, "adapter_model.safetensors")):
            adapter_path = args.ckpt
    elif not args.base:
        print("[phase3b-eval] WARNING: --ckpt omitted; evaluating base B0 model")

    t_load = time.time()
    backbone = MedGemmaBackbone(model_dir=path_for(cfg, "medgemma_dir"))
    backbone.load(weight_mode="frozen", adapter_path=adapter_path)
    load_s = round(time.time() - t_load, 2)

    visual_head, feat_src = (
        _load_visual_head_from_ckpt(backbone, args.ckpt) if args.ckpt else (None, None)
    )

    out = args.out_dir or output_dir(cfg, "phase3b", "eval", args.label)
    os.makedirs(out, exist_ok=True)

    timing = {"model_load_s": load_s}
    result = {
        "label": args.label,
        "dataset": args.dataset,
        "split": "val",
        "ckpt": args.ckpt,
        "has_adapter": adapter_path is not None,
        "has_visual_head": visual_head is not None,
        "visual_feature_source": feat_src,
        "components_requested": components,
        "limit": args.limit,
        "checkpoint": MN.checkpoint_identity(path_for(cfg, "medgemma_dir"), adapter_path),
        "library_versions": MN.library_versions(),
        **run_identity(f"configs/datasets/{args.dataset}.yaml", cfg, cfg["repo_root"]),
    }

    # 1. Visual head evaluation
    if "visual" in components:
        if visual_head is None:
            result["visual_head_eval"] = {"status": "NOT_APPLICABLE: checkpoint has no visual_head"}
        else:
            t0 = time.time()
            eval_entries = val_entries[:args.limit] if args.limit else val_entries
            result["visual_head_eval"] = eval_visual_head(
                backbone, visual_head, eval_entries,
                feature_source=feat_src, batch_size=args.batch_visual, out_dir=out,
            )
            timing["visual_s"] = round(time.time() - t0, 2)
            print(
                f"[phase3b-eval] visual: core10 macro AUROC "
                f"{result['visual_head_eval']['macro_core10']['auroc']} "
                f"in {timing['visual_s']} s",
                flush=True,
            )

    # Load frozen validation sheet for score / report_loss / generate / clinical
    sheet, sheet_sha = MN.load_sheet(sheet_path)
    if sheet["meta"]["split"] != "val":
        raise SystemExit("validation sheet split must be 'val'")
    sheet_studies = sorted({r["study_id"] for r in sheet["rows"]})
    if args.limit:
        sheet_studies = sheet_studies[:args.limit]
    sheet_entries = [by_id[s] for s in sheet_studies]
    result["sheet_sha256"] = sheet_sha
    result["n_sheet_studies"] = len(sheet_studies)
    result["n_sheet_patients"] = len({e.patient_id for e in sheet_entries})

    # 2. Fixed-sheet Fact QA scoring (5 conditions)
    if "score" in components:
        t0 = time.time()
        rows = MN.filter_rows(sheet, sheet_studies)
        records = MN.score_rows(backbone, rows, batch_size=args.batch_score, log=print)
        timing["score_s"] = round(time.time() - t0, 2)
        with open(os.path.join(out, "records.jsonl"), "w") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")
        m0_res = MN.as_result(records, len(sheet_studies))
        result["m0"] = VD.summarize(m0_res)
        result["fact_calibration_correct_image"] = MN.fact_calibration(records)
        result["lm_fact_visual_metrics"] = _lm_fact_visual_metrics(records)

        # Matched-pair pairwise ranking accuracy + dependence-aware CIs
        pairs = m0_res["pairs"]
        if pairs:
            by_pid = {}
            for r in records:
                if r["condition"] == VD.MATCHED_OPPOSITE and r["pair_id"]:
                    if r["study_role"] == "positive":
                        by_pid[r["pair_id"]] = (r["patient_id"], r["image_patient_id"])
                    else:
                        by_pid[r["pair_id"]] = (r["image_patient_id"], r["patient_id"])
            rank_vals, pos_p, neg_p = [], [], []
            for p in pairs:
                if p["pair_id"] in by_pid:
                    pp, np_ = by_pid[p["pair_id"]]
                    pos_p.append(pp)
                    neg_p.append(np_)
                    rank_vals.append(
                        1.0 if p["p_yes_positive_image"] > p["p_yes_negative_image"]
                        else (0.5 if p["p_yes_positive_image"] == p["p_yes_negative_image"] else 0.0)
                    )
            result["matched_pair_ranking"] = P3M.dependence_aware_pair_ci(rank_vals, pos_p, neg_p)
        print(f"[phase3b-eval] score: {len(records)} records in {timing['score_s']} s", flush=True)

    # 3. Independent 2x2 Image x Context panel
    if "2x2" in components:
        t0 = time.time()
        res_2x2 = eval_2x2_panel(backbone, panel_path, by_id, limit=args.limit)
        timing["panel_2x2_s"] = round(time.time() - t0, 2)
        write_json(os.path.join(out, "panel_2x2_records.json"), res_2x2)
        result["panel_2x2"] = {k: v for k, v in res_2x2.items() if k != "pair_records"}
        print(
            f"[phase3b-eval] 2x2: conflict_follows_image "
            f"{result['panel_2x2']['summary_2x2'].get('conflict_follows_image', {}).get('mean')} "
            f"in {timing['panel_2x2_s']} s",
            flush=True,
        )

    # 4. Teacher-forced report loss
    if "report_loss" in components:
        t0 = time.time()
        collator = TaskCollator(backbone.processor, 896)
        losses = []
        for e in sheet_entries:
            lv, nt = MN.teacher_forced_report_loss(backbone, collator, e, e.image_paths)
            losses.append({"study_id": e.study_id, "loss": lv, "sup_tokens": nt})
        timing["report_loss_s"] = round(time.time() - t0, 2)
        tot_tok = sum(x["sup_tokens"] for x in losses)
        result["report_loss"] = {
            "n_studies": len(losses),
            "mean_loss": round(float(np.mean([x["loss"] for x in losses])), 5) if losses else None,
            "token_weighted_loss": round(sum(x["loss"] * x["sup_tokens"] for x in losses) / tot_tok, 5) if tot_tok else None,
        }

    # 5 & 6. Report generation + CheXbert clinical metrics
    if "generate" in components or "clinical" in components:
        t0 = time.time()
        instances = build_instances(sheet_entries, "report_sft")
        gens = generate_for_instances(
            backbone, instances,
            max_new_tokens=args.max_new_tokens,
            do_sample=False, num_beams=1,
            image_root="", batch_size=args.batch_gen, log=print,
        )
        timing["generate_s"] = round(time.time() - t0, 2)
        hyps = [g["prediction"] for g in gens]
        refs = [g["reference"] for g in gens]
        views = [(by_id[g["study_id"]].views[0] if by_id[g["study_id"]].views else "UNK") for g in gens]
        write_predictions(
            os.path.join(out, "predictions.jsonl"),
            [
                {
                    "study_id": g["study_id"],
                    "prediction": g["prediction"],
                    "reference": g["reference"],
                    "n_images": g["n_images"],
                    "method": f"phase3b:{args.label}",
                    "dataset": args.dataset,
                    "split": "val",
                }
                for g in gens
            ],
        )
        result["generation_quality"] = P3M.report_generation_quality(hyps, views=views)
        result["rule_fact_metrics"] = fact_metrics(hyps, refs)
        result["rule_fact_metrics_note"] = "unaudited rule parser reference agreement — not confirmatory visual truth"

        if "clinical" in components:
            t0 = time.time()
            labeler = CheXbertLabeler(
                path_for(cfg, "ckpt_zoo_dir"),
                device=backbone.device_name,
                batch_size=args.batch_label,
            )
            pred_st = labeler.label(hyps)
            ref_st = labeler.label(refs)
            timing["clinical_s"] = round(time.time() - t0, 2)
            np.savez_compressed(
                os.path.join(out, "chexbert_labels.npz"),
                study_ids=np.array([g["study_id"] for g in gens]),
                patient_ids=np.array([by_id[g["study_id"]].patient_id for g in gens]),
                views=np.array(views),
                pred=pred_st,
                ref=ref_st,
            )
            result["chexbert_provenance"] = labeler.provenance
            result["chexbert_5main"] = binarised_prf(pred_st, ref_st, conditions=MAIN_OBSERVATIONS)
            result["chexbert_14all"] = binarised_prf(pred_st, ref_st, conditions=C.CONDITIONS)
            ap_idx = [i for i, v in enumerate(views) if v == "AP"]
            pa_idx = [i for i, v in enumerate(views) if v == "PA"]
            if ap_idx:
                result["chexbert_5main_AP"] = binarised_prf(pred_st[ap_idx], ref_st[ap_idx], MAIN_OBSERVATIONS)
            if pa_idx:
                result["chexbert_5main_PA"] = binarised_prf(pred_st[pa_idx], ref_st[pa_idx], MAIN_OBSERVATIONS)
            print(
                f"[phase3b-eval] chexbert: 5main macro={result['chexbert_5main']['macro_f1']} "
                f"micro={result['chexbert_5main']['micro_f1']} in {timing['clinical_s']} s",
                flush=True,
            )

    if torch.cuda.is_available():
        timing["peak_gpu_mb"] = int(torch.cuda.max_memory_allocated() // (2 ** 20))
    timing["wall_seconds_total"] = round(time.time() - t0_all, 2)
    timing["gpu_hours_total"] = round(timing["wall_seconds_total"] / 3600.0, 5)
    result["timing"] = timing
    write_json(os.path.join(out, "summary.json"), result)
    write_json(os.path.join(out, "eval.done.json"), {
        "status": "COMPLETED",
        "label": args.label,
        "components": components,
        "gpu_hours_total": timing["gpu_hours_total"],
        "peak_gpu_mb": timing.get("peak_gpu_mb", 0),
        "completed_at": time.strftime("%F %T"),
    })
    print(f"[phase3b-eval] DONE {args.label}: {timing['gpu_hours_total']:.4f} GPU-h -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
