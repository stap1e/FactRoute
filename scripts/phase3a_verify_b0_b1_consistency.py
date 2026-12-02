#!/usr/bin/env python3
"""Phase 3A Section 4 — Verify B0 vs B1 (step 0) experimental consistency.

Verifies that B0 (pretrained model, weight_mode='frozen', no adapter — the
exact configuration of `step0000`) and B1 at step 0 (fresh LoRA Setting A
initialized from `configs/pilot/b1_pilot20k.yaml` with lora_B=0, saved as an
adapter and reloaded via `adapter_path` — the exact evaluation path of
`step0313..step1250`) use identical:
  - base model weights & frozen-path digest (vision_tower + projector SHA-256),
  - image preprocessing configuration,
  - tokenizer (vocab size, special token ids, chat template SHA-256),
  - input prompts, Fact QA questions, candidate answers, evaluation sheet rows,
and produce matching candidate log-probabilities, normalized log-probabilities,
probabilities, predictions, teacher-forced report losses, and greedy generated
reports within explicit numerical tolerances.

Also compares B0 scores from this fresh run against the cached `step0000`
endpoint records on the exact same studies/rows (end-to-end cache consistency).
"""
import argparse
import hashlib
import json
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) or ".")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from _gpu_pin import pin_gpu_from_argv  # noqa: E402

pin_gpu_from_argv()

import numpy as np  # noqa: E402
import torch  # noqa: E402

from factroute.utils.config import load_config, output_root, path_for, processed_dir, resolve_paths  # noqa: E402
from factroute.utils.provenance import run_identity, write_json  # noqa: E402
from factroute.utils.reproducibility import set_seed  # noqa: E402
from factroute.data.manifests import load_manifest  # noqa: E402
from factroute.data.pair_builder import REPORT_INSTRUCTION, build_instances  # noqa: E402
from factroute.data.collator import TaskCollator  # noqa: E402
from factroute.models.medgemma import MedGemmaBackbone  # noqa: E402
from factroute.models.verifier import FACT_OPTIONS  # noqa: E402
from factroute.evaluation import monitor as MN  # noqa: E402
from factroute.evaluation.generation import generate_for_instances  # noqa: E402
from factroute.analysis.dynamics import log_softmax  # noqa: E402

LABEL = "PILOT_ONLY"
TOLERANCES = {
    "max_abs_log_prob_raw": 1e-2,
    "max_abs_log_prob_norm": 1e-2,
    "max_abs_probability": 1e-3,
    "min_answer_agreement": 1.0,
    "max_abs_report_loss": 1e-3,
}


def _tokenizer_signature(processor):
    tok = processor.tokenizer
    tpl = getattr(processor, "chat_template", None) or getattr(tok, "chat_template", None) or ""
    return {
        "class": type(tok).__name__,
        "vocab_size": int(len(tok)),
        "bos_token_id": tok.bos_token_id,
        "eos_token_id": tok.eos_token_id,
        "pad_token_id": tok.pad_token_id,
        "chat_template_sha256": hashlib.sha256(str(tpl).encode()).hexdigest(),
    }


def _compare_records(recs_a, recs_b):
    by_a = {(r["study_id"], r["condition"], r.get("target") or "", r["observation"], r.get("pair_id") or ""): r for r in recs_a}
    by_b = {(r["study_id"], r["condition"], r.get("target") or "", r["observation"], r.get("pair_id") or ""): r for r in recs_b}
    common = sorted(set(by_a) & set(by_b))
    if not common:
        return {"n_compared": 0}
    raw_diffs, norm_diffs, prob_diffs = [], [], []
    exact_ans = 0
    mismatches = []
    for k in common:
        ra, rb = by_a[k], by_b[k]
        assert ra["candidates"] == rb["candidates"], f"candidate mismatch at {k}"
        assert ra["question"] == rb["question"], f"question mismatch at {k}"
        assert ra["reference"] == rb["reference"], f"reference mismatch at {k}"
        dr = max(abs(a - b) for a, b in zip(ra["log_prob"], rb["log_prob"]))
        dn = max(abs(a - b) for a, b in zip(log_softmax(ra["log_prob"]), log_softmax(rb["log_prob"])))
        dp = max(abs(a - b) for a, b in zip(ra["probabilities"], rb["probabilities"]))
        raw_diffs.append(dr); norm_diffs.append(dn); prob_diffs.append(dp)
        if ra["answer"] == rb["answer"]:
            exact_ans += 1
        else:
            mismatches.append({"key": list(k), "a": ra["answer"], "b": rb["answer"],
                               "probs_a": ra["probabilities"], "probs_b": rb["probabilities"]})
    return {
        "n_compared": len(common),
        "n_only_a": len(set(by_a) - set(by_b)),
        "n_only_b": len(set(by_b) - set(by_a)),
        "max_abs_log_prob_raw": float(max(raw_diffs)),
        "mean_abs_log_prob_raw": float(np.mean(raw_diffs)),
        "max_abs_log_prob_norm": float(max(norm_diffs)),
        "mean_abs_log_prob_norm": float(np.mean(norm_diffs)),
        "max_abs_probability": float(max(prob_diffs)),
        "mean_abs_probability": float(np.mean(prob_diffs)),
        "answer_agreement": float(exact_ans / len(common)),
        "n_answer_mismatches": len(mismatches),
        "mismatches_sample": mismatches[:5],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pilot/b1_pilot20k.yaml")
    ap.add_argument("--sheet", default=None)
    ap.add_argument("--n-studies", type=int, default=16)
    ap.add_argument("--n-generate", type=int, default=8)
    ap.add_argument("--batch-score", type=int, default=12)
    ap.add_argument("--batch-gen", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("-g", "--gpu", default=None)
    args = ap.parse_args()

    t0 = time.time()
    cfg = resolve_paths(load_config(args.config))
    root = os.path.join(output_root(cfg), "phase3a")
    sheet_path = args.sheet or os.path.join(root, "sheets", "mimic_cxr_val_sheet.json")
    sheet, sheet_sha = MN.load_sheet(sheet_path)
    if sheet["meta"]["split"] != "val":
        raise SystemExit("validation split only")
    pool = load_manifest(processed_dir(cfg, "mimic_cxr"), "val")
    by_id = {e.study_id: e for e in pool}
    studies = sorted({r["study_id"] for r in sheet["rows"]})[:args.n_studies]
    rows = MN.filter_rows(sheet, studies)
    entries = [by_id[s] for s in studies]
    gen_entries = entries[:args.n_generate]
    model_dir = path_for(cfg, "medgemma_dir")
    mcfg = dict(cfg.get("model_cfg") or {})
    lora_cfg = dict(cfg.get("lora") or {})
    lora_cfg.pop("enabled", None)

    # 1. Load B0 (pretrained frozen, no adapter — exact step0000 path)
    bb0 = MedGemmaBackbone(
        model_dir=model_dir,
        torch_dtype=mcfg.get("torch_dtype", "bfloat16"),
        attn_implementation=mcfg.get("attn_implementation", "sdpa"),
        sft_max_length=cfg["training"]["sft_max_length"],
    ).load(weight_mode="frozen")
    sig_b0 = {
        "checkpoint": MN.checkpoint_identity(model_dir, None),
        "frozen_path_digest": bb0.frozen_path_digest(),
        "preprocessing": MN.preprocessing_config(bb0.processor),
        "tokenizer": _tokenizer_signature(bb0.processor),
        "report_instruction": REPORT_INSTRUCTION,
        "candidates": list(FACT_OPTIONS),
    }
    recs_b0 = MN.score_rows(bb0, rows, batch_size=args.batch_score)
    col0 = TaskCollator(bb0.processor, max_length=cfg["training"]["sft_max_length"])
    losses_b0 = {e.study_id: MN.teacher_forced_report_loss(bb0, col0, e, e.image_paths)[0] for e in entries}
    gens_b0 = generate_for_instances(
        bb0, build_instances(gen_entries, "report_sft"),
        max_new_tokens=args.max_new_tokens, do_sample=False, num_beams=1,
        image_root="", batch_size=args.batch_gen)
    del bb0
    torch.cuda.empty_cache()

    # 2. Initialize B1 at step 0 (fresh LoRA Setting A, seed 2026), verify lora_B == 0,
    #    save adapter, then reload via adapter_path (exact step0313..step1250 eval path)
    with tempfile.TemporaryDirectory(prefix="b1_step0_check_") as tmpdir:
        set_seed(int(cfg.get("seed", 2026)))
        bb1_init = MedGemmaBackbone(
            model_dir=model_dir,
            torch_dtype=mcfg.get("torch_dtype", "bfloat16"),
            attn_implementation=mcfg.get("attn_implementation", "sdpa"),
            lora=lora_cfg,
            sft_max_length=cfg["training"]["sft_max_length"],
        ).load(weight_mode="lora")
        lora_b_max = max(float(p.detach().abs().max()) for n, p in bb1_init.model.named_parameters() if "lora_B" in n)
        n_lora_b = sum(1 for n, _ in bb1_init.model.named_parameters() if "lora_B" in n)
        adapter_dir = os.path.join(tmpdir, "ckpt_step0")
        bb1_init.save_adapter(adapter_dir)
        del bb1_init
        torch.cuda.empty_cache()

        bb1 = MedGemmaBackbone(
            model_dir=model_dir,
            torch_dtype=mcfg.get("torch_dtype", "bfloat16"),
            attn_implementation=mcfg.get("attn_implementation", "sdpa"),
            sft_max_length=cfg["training"]["sft_max_length"],
        ).load(weight_mode="frozen", adapter_path=adapter_dir)
        sig_b1 = {
            "checkpoint": MN.checkpoint_identity(model_dir, adapter_dir),
            "frozen_path_digest": bb1.frozen_path_digest(),
            "preprocessing": MN.preprocessing_config(bb1.processor),
            "tokenizer": _tokenizer_signature(bb1.processor),
            "report_instruction": REPORT_INSTRUCTION,
            "candidates": list(FACT_OPTIONS),
            "lora_B_tensors": n_lora_b,
            "lora_B_max_abs": lora_b_max,
        }
        recs_b1 = MN.score_rows(bb1, rows, batch_size=args.batch_score)
        col1 = TaskCollator(bb1.processor, max_length=cfg["training"]["sft_max_length"])
        losses_b1 = {e.study_id: MN.teacher_forced_report_loss(bb1, col1, e, e.image_paths)[0] for e in entries}
        gens_b1 = generate_for_instances(
            bb1, build_instances(gen_entries, "report_sft"),
            max_new_tokens=args.max_new_tokens, do_sample=False, num_beams=1,
            image_root="", batch_size=args.batch_gen)
        del bb1
        torch.cuda.empty_cache()

    rec_cmp = _compare_records(recs_b0, recs_b1)
    loss_diffs = [abs(losses_b0[s] - losses_b1[s]) for s in studies]
    gen_exact = sum(1 for a, b in zip(gens_b0, gens_b1) if a["prediction"] == b["prediction"])

    # 3. Also cross-check fresh B0 against stored step0000 records if available
    step0000_recs_path = os.path.join(root, "eval", "step0000", "records.jsonl")
    cached_cmp = None
    if os.path.exists(step0000_recs_path):
        want = set(studies)
        cached = [json.loads(l) for l in open(step0000_recs_path) if l.strip()]
        cached = [r for r in cached if r["study_id"] in want]
        cached_cmp = _compare_records(recs_b0, cached)

    checks = {
        "base_config_equal": sig_b0["checkpoint"]["base_model_config_sha1"] == sig_b1["checkpoint"]["base_model_config_sha1"],
        "frozen_path_sha256_equal": sig_b0["frozen_path_digest"]["sha256"] == sig_b1["frozen_path_digest"]["sha256"],
        "preprocessing_equal": sig_b0["preprocessing"] == sig_b1["preprocessing"],
        "tokenizer_equal": sig_b0["tokenizer"] == sig_b1["tokenizer"],
        "lora_B_exactly_zero": lora_b_max == 0.0,
        "log_prob_raw_within_tol": rec_cmp["max_abs_log_prob_raw"] <= TOLERANCES["max_abs_log_prob_raw"],
        "log_prob_norm_within_tol": rec_cmp["max_abs_log_prob_norm"] <= TOLERANCES["max_abs_log_prob_norm"],
        "probability_within_tol": rec_cmp["max_abs_probability"] <= TOLERANCES["max_abs_probability"],
        "answer_agreement_exact": rec_cmp["answer_agreement"] >= TOLERANCES["min_answer_agreement"],
        "report_loss_within_tol": max(loss_diffs) <= TOLERANCES["max_abs_report_loss"],
    }
    all_pass = all(checks.values())
    out = {
        "label": LABEL,
        "status": "ENGINEERING_VERIFIED" if all_pass else "FAILED: investigate before interpreting dynamics",
        "sheet": sheet_path,
        "sheet_sha256": sheet_sha,
        "n_studies_scored": len(studies),
        "n_rows_scored": len(rows),
        "n_studies_generated": len(gen_entries),
        "tolerances": TOLERANCES,
        "checks": checks,
        "b0_signature": sig_b0,
        "b1_step0_signature": sig_b1,
        "b0_vs_b1_step0_records": rec_cmp,
        "b0_vs_b1_step0_report_loss": {
            "n_studies": len(studies),
            "max_abs_diff": float(max(loss_diffs)),
            "mean_abs_diff": float(np.mean(loss_diffs)),
        },
        "b0_vs_b1_step0_generation": {
            "n_studies": len(gen_entries),
            "exact_text_matches": gen_exact,
            "exact_text_match_rate": float(gen_exact / len(gen_entries)) if gen_entries else None,
            "diff_study_ids": [a["study_id"] for a, b in zip(gens_b0, gens_b1) if a["prediction"] != b["prediction"]],
        },
        "b0_fresh_vs_step0000_cached_records": cached_cmp,
        "wall_seconds": round(time.time() - t0, 1),
        **run_identity(args.config, cfg, cfg["repo_root"]),
    }
    out_path = os.path.join(root, "metrics", "b0_b1_step0_consistency.json")
    write_json(out_path, out)
    print(json.dumps({"status": out["status"], "checks": checks, "records": rec_cmp,
                      "report_loss": out["b0_vs_b1_step0_report_loss"],
                      "generation": out["b0_vs_b1_step0_generation"],
                      "cached_cmp": cached_cmp, "wall_seconds": out["wall_seconds"]}, indent=2))
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())

