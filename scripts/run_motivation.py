#!/usr/bin/env python3
"""Motivation experiment drivers (Phase-2 authorised subset):

  m1            evidence availability statistics from extracted facts
                -> <outputs_root>/metrics/motivation1_report.md (+ csv + json)
  m3-features   extract frozen vision / projected features for probe training
                (GPU; small n by default — Phase 2 only verifies correctness)
  m0            visual dependency of fact answers / reports under image and text
                interventions, one or several checkpoints
                -> <outputs_root>/m0/<dataset>/<split>/<run_id>/ (task B)
  m3-layers     layer-wise frozen features (vision, projector, image tokens,
                question tokens, fact-answer probabilities, report facts) for
                probes, in a cache keyed by checkpoint / layers / pooling /
                preprocessing -> <outputs_root>/probes/ (task C)
  factgen       fact-conditioned report generation, arms A-F
                -> <outputs_root>/factgen/<dataset>/<split>/<run_id>/ (task G)

All output paths come from configs/paths.yaml (outputs_root on the large
/data disk). v1 hard-coded `outputs/...` relative to the working directory
(review MJ-12).

M1 is a RULE-BASED measurement: the mention facts come from report_parser
(P=0.56 / R=0.49 against the stored labeler for positive mentions) and the
evidence rules are keyword rules. Its numbers are motivation-scale estimates
and must be reported with that caveat; they are not H1 evidence by themselves.
"""
import argparse
import csv
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) or ".")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from _gpu_pin import pin_gpu_from_argv  # noqa: E402

pin_gpu_from_argv()

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from factroute.utils.config import load_config, resolve_paths, path_for, output_dir, output_root, processed_dir  # noqa: E402,E501
from factroute.utils.provenance import run_identity, write_json  # noqa: E402
from factroute.data.schemas import FactRecord, fact_source_distribution  # noqa: E402
from factroute.data.fact_extractor import read_fact_cache  # noqa: E402
from factroute.data import label_semantics as LS
from factroute.data import subsets as SB  # noqa: E402
from factroute.data.report_parser import PARSER_VERSION  # noqa: E402
from factroute import constants as C  # noqa: E402

LABEL_BLANK = -9          # y_* marker for cells without a label (distinct from -1 = uncertain)
M1_NOTE = ("NOTE: this measures evidence AVAILABILITY with keyword rules over rule-parsed "
           "mentions (parser version %s); it is not image identifiability and sufficiency "
           "stays Unknown (spec §10). Smoke-scale samples are not research numbers.")


def _split_of(path):
    for split in ("train", "val", "test"):
        if f"_{split}_" in os.path.basename(path):
            return split
    return "unknown"


def m1(args):
    cfg = resolve_paths(load_config("configs/base.yaml"))
    facts_dir = os.path.join(output_root(cfg), "facts")
    files = [args.facts] if args.facts else (
        sorted(f for f in os.listdir(facts_dir) if f.endswith(".jsonl"))
        if os.path.isdir(facts_dir) else [])
    if not files:
        print("[m1] no fact files; run scripts/extract_facts.py first")
        return 1
    metrics_dir = output_dir(cfg, "metrics")
    rows, md = [], ["# Motivation 1 — evidence availability (auto-generated)", ""]
    stats = {"parser_version": PARSER_VERSION, "files": []}
    for name in files:
        ff = name if args.facts else os.path.join(facts_dir, name)
        name = os.path.basename(ff)
        try:
            records = read_fact_cache(ff)           # refuses caches without provenance
        except FileNotFoundError as err:
            print(f"[m1] {name}: {err}")
            return 1
        facts = [FactRecord.from_dict(x) for r in records for x in r["facts"]]
        if not facts:
            continue
        dist = fact_source_distribution(facts)
        unavailable = sum(n for k, n in dist.items() if k.endswith("|unavailable"))
        mention_like = sum(n for k, n in dist.items() if not k.startswith("current_image|"))
        row = {"file": name, "split": _split_of(ff), "n_studies": len(records),
               "n_facts": len(facts), "n_unavailable": unavailable,
               "frac_not_current_image": round(mention_like / len(facts), 4), **dist}
        rows.append(row)
        stats["files"].append(row)
        md += [f"## `{name}` (split: {row['split']})", f"- {len(facts)} facts from "
               f"{len(records)} studies",
               "- required_evidence|availability: " + json.dumps(dist),
               f"- facts whose required evidence is NOT the current image: "
               f"{mention_like} ({100 * mention_like / len(facts):.1f}%)", ""]
    csv_path = os.path.join(metrics_dir, "fact_source_distribution.csv")
    fields = sorted({k for r in rows for k in r})
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    md += ["CSV: `" + csv_path + "`", "", M1_NOTE % PARSER_VERSION]
    with open(os.path.join(metrics_dir, "motivation1_report.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    write_json(os.path.join(metrics_dir, "motivation1_stats.json"), stats)
    for r in rows:
        print(f"[m1] {r['file']}: {r['n_facts']} facts / {r['n_studies']} studies, "
              f"{100 * r['frac_not_current_image']:.1f}% need evidence other than the current image")
    print(f"[m1] -> {metrics_dir}/motivation1_report.md ({len(rows)} files)")
    return 0


def _study_image_feature(backbone, images):
    """Study-level features: mean over the study's images (MIMIC studies carry
    exactly one image; IU X-ray studies carry two views)."""
    vis, proj = [], []
    for img in images:
        pv = backbone.processor(text=["<start_of_image>"], images=[img],
                                add_special_tokens=False, return_tensors="pt")["pixel_values"]
        v, p = backbone.extract_vision_and_projected(pv.to(backbone.device_name))
        vis.append(v[0].float().cpu().numpy())
        proj.append(p[0].float().cpu().numpy())
    return np.mean(vis, axis=0), np.mean(proj, axis=0)


def m3_features(args):
    from factroute.data.manifests import load_manifest
    from factroute.models.medgemma import MedGemmaBackbone

    cfg = resolve_paths(load_config(f"configs/datasets/{args.dataset}.yaml"))
    backbone = MedGemmaBackbone(model_dir=path_for(cfg, "medgemma_dir"))
    backbone.load(weight_mode="frozen")
    feats, n_multi, n_missing = {}, 0, 0
    for split in ("train", "val", "test"):
        entries = load_manifest(processed_dir(cfg, args.dataset), split)[:args.limit]
        X_v, X_p, ys, ids, pats = [], [], {c: [] for c in C.CONDITIONS}, [], []
        for e in entries:
            try:
                images = [Image.open(p).convert("RGB") for p in e.image_paths]
            except FileNotFoundError:
                n_missing += 1
                continue                      # ids/features stay aligned
            n_multi += len(images) > 1
            v, p = _study_image_feature(backbone, images)
            X_v.append(v)
            X_p.append(p)
            ids.append(e.study_id)
            pats.append(e.patient_id)
            for c in C.CONDITIONS:            # binary eligibility: 1 positive, 0 EXPLICIT negative,
                # LABEL_BLANK = masked (no polarity / merged zero / uncertain / no label)
                ys[c].append({LS.BINARY_POSITIVE: 1, LS.BINARY_NEGATIVE: 0}.get(
                    LS.supervision_eligibility(LS.resolve_label(e, c))["binary"], LABEL_BLANK))
            if len(ids) % 20 == 0:
                print(f"[m3-features] {split}: {len(ids)}")
        feats[f"vision_{split}"] = np.array(X_v)
        feats[f"projected_{split}"] = np.array(X_p)
        feats[f"study_ids_{split}"] = np.array(ids)
        feats[f"patient_ids_{split}"] = np.array(pats)
        for c in C.CONDITIONS:
            feats[f"y_{c}_{split}"] = np.array(ys[c], dtype=np.int64)
    meta = {"dataset": args.dataset, "limit_per_split": args.limit,
            "feature": "frozen SigLIP vision tower / + multi-modal projector, mean over "
                       "sequence and over the study's images",
            "label_markers": {"1": "positive (stored 1.0)",
                              "0": "explicit negative (official CheXpert negated mention)",
                              str(LABEL_BLANK): "masked: no labeler polarity / merged "
                                                "zero / uncertain / no label"},
            "label_semantics": "factroute.data.label_semantics (task A)",
            "n_multi_image_studies": n_multi, "n_missing_images": n_missing,
            "created": time.strftime("%F %T"), **run_identity(f"configs/datasets/{args.dataset}.yaml",
                                                              cfg, cfg["repo_root"])}
    probes_dir = output_dir(cfg, "probes")
    out = os.path.join(probes_dir, f"features_{args.dataset}.npz")
    np.savez_compressed(out, meta=json.dumps(meta), **feats)
    print(f"[m3-features] -> {out} | multi-image studies {n_multi}, missing images {n_missing} "
          f"({time.strftime('%F %T')})")
    return 0


SPLITS = ("train", "val", "test")


def _split_studies_files(values):
    out = {}
    for v in values or []:
        split, _, path = v.partition("=")
        if not path or split not in SPLITS:
            raise SystemExit(f"--studies-file expects SPLIT=PATH with SPLIT in {SPLITS}: {v!r}")
        out[split] = path
    return out


def m3_layers(args):
    args.studies_file = _split_studies_files(args.studies_file)
    """Layer-wise frozen features for probes (task C) -> one keyed cache under
    <outputs_root>/probes/. Keys: {feature}|{split}; question-specific features
    carry their own row ids ({ids}|{feature}|{split}) because they exist only
    for studies whose label for that observation is eligible."""
    from factroute.data.manifests import load_manifest
    from factroute.data.report_parser import parse_report
    from factroute.data.pair_builder import REPORT_INSTRUCTION
    from factroute.models.medgemma import MedGemmaBackbone
    from factroute.models import layer_features as LF
    from factroute.evaluation.visual_dependency import question_for
    from factroute.utils.jsonl import write_predictions

    cfg = resolve_paths(load_config(f"configs/datasets/{args.dataset}.yaml"))
    model_dir = path_for(cfg, "medgemma_dir")
    backbone = MedGemmaBackbone(model_dir=model_dir)
    backbone.load(weight_mode="frozen", adapter_path=args.adapter)
    obs = list(C.CONDITIONS) if args.conditions == "all" else args.conditions.split(",")
    unknown = set(obs) - set(C.CONDITIONS)
    if unknown:
        raise SystemExit(f"unknown observations {sorted(unknown)}")
    extractor = LF.StudyFeatureExtractor(backbone, pooling=args.pooling)
    prep = LF.preprocessing_config(backbone.processor)
    ckpt = LF.checkpoint_identity(model_dir, args.adapter)
    frozen = backbone.frozen_path_digest()        # computed before any extraction (fails fast)
    subsets = getattr(args, "studies_file", None) or {}          # Phase 3A: frozen subsets per split
    subset_shas = {}
    for split, sub_path in subsets.items():
        _, subset_shas[split] = SB.read_manifest(sub_path)       # hash-verified
    limit = args.limit if (args.limit is not None or subsets) else 2
    key = LF.cache_key(args.dataset, ckpt, LF.DEPTH_FRACTIONS, args.pooling, prep, obs,
                       scope={"limit_per_split": limit,
                              "question_features": bool(args.question_features),
                              "reports": bool(args.reports),
                              "subsets": subset_shas})            # different studies -> different cache

    arrays, generated = {}, []
    counts = {}
    # with frozen subsets only those splits are read (Phase 3A: never the test split)
    splits = [sp for sp in SPLITS if not subsets or sp in subsets]
    for split in splits:
        pool = load_manifest(processed_dir(cfg, args.dataset), split)
        if subsets.get(split):
            rows, _ = SB.read_manifest(subsets[split])
            by_id = {e.study_id: e for e in pool}
            missing = [r["study_id"] for r in rows if r["study_id"] not in by_id]
            if missing or any(r["split"] != split for r in rows):
                raise SystemExit(f"studies file for {split} holds {len(missing)} foreign studies")
            entries = [by_id[r["study_id"]] for r in rows][:limit]   # the frozen order
        else:
            entries = pool[:limit]
        ids, pats = [], []
        ys = {c: [] for c in C.CONDITIONS}
        feats = {}
        report_codes = {c: [] for c in C.CONDITIONS}

        def add(name, vec, study_id):
            feats.setdefault(name, {"vec": [], "ids": []})
            feats[name]["vec"].append(np.asarray(vec, dtype=np.float32))
            feats[name]["ids"].append(study_id)

        n_missing = 0
        split_t0 = time.time()
        for e in entries:
            try:
                images = [Image.open(p).convert("RGB") for p in e.image_paths]
            except FileNotFoundError:
                n_missing += 1
                continue
            cells = LS.labelled_cells(e)
            questions = {l.entity: question_for(l.entity) for l in cells
                         if l.polarity != LS.UNKNOWN and l.entity in obs}
            f = extractor.study_features(images, questions if args.question_features else None)
            for name, vec in f.items():
                add(name, vec, e.study_id)
            ids.append(e.study_id)
            pats.append(e.patient_id)
            for l in cells:
                ys[l.entity].append({LS.BINARY_POSITIVE: 1, LS.BINARY_NEGATIVE: 0}.get(
                    LS.supervision_eligibility(l)["binary"], LABEL_BLANK))
            if args.reports:
                text = backbone.generate_report(
                    {"images": [images], "texts": [REPORT_INSTRUCTION]},
                    max_new_tokens=args.max_new_tokens)[0]
                mentions, _ = parse_report(text)
                generated.append({"study_id": e.study_id, "prediction": text,
                                  "reference": e.report["findings"], "n_images": len(images),
                                  "dataset": args.dataset, "split": split})
            for c in C.CONDITIONS:
                if not args.reports:
                    report_codes[c].append(-9)                  # not generated
                    continue
                found = [m for m in mentions if m["cond"] == c]
                report_codes[c].append(1 if any(m["polarity"] == "present" for m in found)
                                       else 0 if any(m["polarity"] == "absent" for m in found)
                                       else -1)                 # -1: not stated (abstention)
            if len(ids) % 5 == 0 or len(ids) == len(entries):
                print(f"[m3-layers] {split}: {len(ids)} studies | {(time.time() - split_t0) / len(ids):.2f} "
                      f"s per study", flush=True)
        counts[split] = {"n_studies": len(ids), "n_missing_images": n_missing}
        arrays[f"study_ids|{split}"] = np.array(ids)
        arrays[f"patient_ids|{split}"] = np.array(pats)
        for c in C.CONDITIONS:
            arrays[f"y|{c}|{split}"] = np.array(ys[c], dtype=np.int64)
            arrays[f"report_fact_{c}|{split}"] = np.array(report_codes[c], dtype=np.int64)
        for name, d in feats.items():
            arrays[f"{name}|{split}"] = np.stack(d["vec"])
            if d["ids"] != ids:                                  # question-specific rows
                arrays[f"ids|{name}|{split}"] = np.array(d["ids"])
    meta = {"cache_format": "layers-v1", "cache_key": key, "counts": counts,
            "extractor": extractor.spec(),
            "subsets": {k: {"file": v, "sha256": subset_shas[k]} for k, v in subsets.items()},
            "frozen_path": frozen,                             # setting A: must match across checkpoints
            "trainable_feature_path": backbone.feature_path_trainable()[:3],
            "label": "PILOT_ONLY" if subsets else None,
            "label_markers": {"1": "positive", "0": "explicit negative",
                              str(LABEL_BLANK): "masked"},
            "report_fact_codes": {"1": "asserted present", "0": "explicitly negated",
                                  "-1": "not stated", "-9": "no report generated"},
            "created": time.strftime("%F %T"), **run_identity(f"configs/datasets/{args.dataset}.yaml",
                                                              cfg, cfg["repo_root"])}
    probes_dir = output_dir(cfg, "probes")
    out = (getattr(args, "out_name", None) and os.path.join(probes_dir, args.out_name)) or \
        os.path.join(probes_dir, LF.cache_filename(args.dataset, key["sha1"]))
    if os.path.exists(out):
        print(f"[m3-layers] WARNING: overwriting an existing cache with the same key: {out}")
    np.savez_compressed(out, meta=json.dumps(meta, default=str), **arrays)
    if generated:
        write_predictions(os.path.join(probes_dir, f"reports_{key['sha1']}.jsonl"), generated)
    print(f"[m3-layers] {counts} -> {out} ({len(arrays)} arrays, cache {key['sha1']})")
    return 0


def _checkpoint_label(label):
    """'step120' / '120' -> step 120; anything else -> None (no step claimed)."""
    digits = label[4:] if label.startswith("step") else label
    return int(digits) if digits.isdigit() else None


def m0(args):
    """Visual dependency of fact answers and reports under image/text interventions."""
    from factroute.data.manifests import load_manifest
    from factroute.data import matched_pairs as MP
    from factroute.data.collator import TaskCollator
    from factroute.data.pair_builder import REPORT_INSTRUCTION
    from factroute.models.medgemma import MedGemmaBackbone
    from factroute.models.verifier import FACT_OPTIONS
    from factroute.evaluation import visual_dependency as VD
    from factroute.utils.jsonl import write_predictions
    import torch

    cfg = resolve_paths(load_config(f"configs/datasets/{args.dataset}.yaml"))
    pool = load_manifest(processed_dir(cfg, args.dataset), args.split)
    entries = pool[:args.limit]
    if not entries:
        raise SystemExit(f"no studies in {args.dataset}/{args.split}")
    conditions = tuple(args.conditions.split(",")) if args.conditions else VD.CONDITIONS
    checkpoints = [(c.split("=", 1)[0], c.split("=", 1)[1]) if "=" in c else ("base", None)
                   for c in (args.adapter or ["base"])]
    run_id = time.strftime("%Y%m%d-%H%M%S")
    out = output_dir(cfg, "m0", args.dataset, args.split, run_id)
    print(f"[m0] {len(entries)} studies of {args.dataset}/{args.split} | conditions "
          f"{list(conditions)} | checkpoints {[c[0] for c in checkpoints]} -> {out}")

    backbone = MedGemmaBackbone(model_dir=path_for(cfg, "medgemma_dir"))
    collator = None                       # rebuilt per checkpoint (processor-bound)

    def scorer(questions, images, context):
        return backbone.score_questions(questions, images, candidates=FACT_OPTIONS, context=context,
                                        batch_size=args.batch_size)

    def generator(images, text):
        return backbone.generate_report({"images": [images], "texts": [text]},
                                        max_new_tokens=args.max_new_tokens)[0]

    def report_loss(entry, images):
        inst = {"task": "report_sft", "study_id": entry.study_id, "instruction": REPORT_INSTRUCTION,
                "target_text": entry.report["findings"], "reference": entry.report["findings"],
                "images": images, "image_paths": ["x"] * len(images)}
        batch = {k: (v.to(backbone.device_name) if torch.is_tensor(v) else v)
                 for k, v in collator([inst]).items()}
        return float(backbone.forward_report(batch).loss)

    def run(label, path, conds):
        nonlocal collator
        if path is None:
            backbone.load(weight_mode="frozen")
        elif backbone.is_peft():
            backbone.load_adapter(path)
        else:
            backbone.load(weight_mode="frozen", adapter_path=path)
        collator = TaskCollator(backbone.processor, 896)
        t0 = time.time()
        result = VD.evaluate(scorer, entries, pool, conditions=conds, seed=args.seed,
                             generator=None if args.no_generate else generator,
                             report_loss_fn=None if args.no_report_loss else report_loss)
        summary = VD.summarize(result)
        summary["pair_quality"] = MP.pair_quality(result["pool_pairs"])
        summary["seconds"] = round(time.time() - t0, 1)
        with open(os.path.join(out, f"records_{label}.jsonl"), "w") as f:
            for r in result["records"]:
                f.write(json.dumps(r) + "\n")
        with open(os.path.join(out, f"pairs_{label}.jsonl"), "w") as f:
            for r in result["pairs"]:
                f.write(json.dumps(r) + "\n")
        if result["generations"]:
            write_predictions(os.path.join(out, f"predictions_{label}.jsonl"), result["generations"])
        return {"label": label, "step": _checkpoint_label(label), "adapter": path,
                "summary": summary}

    results = [run(label, path, conditions) for label, path in checkpoints]
    text_only = None
    if args.text_only_adapter:
        text_only = run("text_only_trained", args.text_only_adapter, (VD.NO_IMAGE,))
        text_only["note"] = ("language-prior control trained WITHOUT images; a different object "
                             "from removing the image at inference time; not an upper bound")
    summary = {
        "experiment": "m0_visual_dependency", "dataset": args.dataset, "split": args.split,
        "n_studies": len(entries),
        "sample": f"first {len(entries)} studies of the split (deterministic; smoke scale)",
        "conditions": list(conditions), "candidates": list(FACT_OPTIONS), "seed": args.seed,
        "generation": None if args.no_generate else {"max_new_tokens": args.max_new_tokens,
                                                     "do_sample": False, "num_beams": 1},
        "checkpoints": results, "text_only_trained_baseline": text_only,
        "notes": ["smoke-scale numbers are pipeline evidence, not scientific results",
                  "MIMIC-CXR may be part of the backbone's pre-training data"],
        **run_identity(f"configs/datasets/{args.dataset}.yaml", cfg, cfg["repo_root"]),
    }
    write_json(os.path.join(out, "summary.json"), summary)
    write_json(os.path.join(out, "run_meta.json"), {
        "experiment": "m0_visual_dependency", "dataset": args.dataset, "split": args.split,
        "n_studies": len(entries), "conditions": list(conditions), "seed": args.seed,
        "checkpoints": [{"label": r["label"], "step": r["step"], "adapter": r["adapter"]}
                        for r in results], "run_id": run_id})
    lines = [f"# M0 visual dependency — {args.dataset}/{args.split}, n={len(entries)}", ""]
    for res in results + ([text_only] if text_only else []):
        s = res["summary"]
        lines.append(f"## checkpoint {res['label']} ({s['seconds']} s)")
        lines.append("| condition | n (labelled) | fact accuracy | majority | G mean | disturbance |")
        lines.append("|---|---|---|---|---|---|")
        for cond, b in s["conditions"].items():
            acc = b["fact_accuracy"]
            g = b.get("visual_contribution_vs_correct_image", {}).get("mean")
            d = b.get("non_target_disturbance", {}).get("mean_abs_probability_change")
            lines.append(f"| {cond} | {acc['n']} | {acc['accuracy']} | {acc['majority_class_rate']} "
                         f"| {g} | {d} |")
        ce = s["context_effect"]
        lines += ["", f"- context effect: follows misleading context in "
                      f"{ce['follows_misleading_context_rate']} of {ce['n']} targets",
                  f"- target sensitivity: {s['target_sensitivity']['sensitivity']} over "
                      f"{s['target_sensitivity']['n_pairs']} matched pairs"]
    with open(os.path.join(out, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"[m0] -> {out}")
    return 0


def factgen(args):
    """Fact-conditioned report generation, arms A-F (task G) -> <outputs_root>/factgen/."""
    from factroute.data.manifests import load_manifest
    from factroute.models.medgemma import MedGemmaBackbone
    from factroute.evaluation import fact_conditioned as FC
    from factroute.utils.jsonl import write_predictions

    cfg = resolve_paths(load_config(f"configs/datasets/{args.dataset}.yaml"))
    pool = load_manifest(processed_dir(cfg, args.dataset), args.split)[:args.limit]
    arms = tuple(args.arms.split(",")) if args.arms else FC.ARMS
    unknown = set(arms) - set(FC.ARMS)
    if unknown:
        raise SystemExit(f"unknown arms {sorted(unknown)}; choose from {FC.ARMS}")
    if args.split == "test" and "C_image_oracle_facts" in arms and not args.allow_oracle_on_test:
        raise SystemExit("arm C uses reference labels: on the test split it is diagnostic-only "
                         "(pass --allow-oracle-on-test and label the output diagnostic_only)")
    run_id = time.strftime("%Y%m%d-%H%M%S")
    out = output_dir(cfg, "factgen", args.dataset, args.split, run_id)
    backbone = MedGemmaBackbone(model_dir=path_for(cfg, "medgemma_dir"))
    backbone.load(weight_mode="frozen", adapter_path=args.adapter)
    results, records = [], []
    for i, e in enumerate(pool):
        images = [Image.open(p).convert("RGB") for p in e.image_paths]
        res = FC.run_arms(backbone, e, images, arms, allow_oracle_on_test=args.allow_oracle_on_test)
        results.append(res)
        records.append({"study_id": e.study_id, "split": e.split,
                        "verifier_agreement": res.get("F_verify_revise", {}).get("verifier_agreement"),
                        "transition": res.get("F_verify_revise", {}).get("transition"),
                        "verifications": res.get("F_verify_revise", {}).get("verifications")})
        print(f"[factgen] {i + 1}/{len(pool)} studies")
    summary = FC.summarize(results, [e.report["findings"] for e in pool])
    for arm in arms:
        rows = [{"study_id": e.study_id, "prediction": r[arm]["prediction"],
                 "reference": e.report["findings"], "n_images": len(e.image_paths),
                 "method": f"factgen:{arm}", "dataset": args.dataset, "split": e.split}
                for e, r in zip(pool, results) if arm in r]
        if rows:
            write_predictions(os.path.join(out, f"predictions_{arm}.jsonl"), rows)
    with open(os.path.join(out, "records.jsonl"), "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    write_json(os.path.join(out, "summary.json"),
               {"experiment": "fact_conditioned_generation", "dataset": args.dataset,
                "split": args.split, "arms": list(arms), "adapter": args.adapter,
                "decoding": {"max_new_tokens": 256, "do_sample": False, "num_beams": 1},
                **summary, **run_identity(f"configs/datasets/{args.dataset}.yaml", cfg,
                                          cfg["repo_root"])})
    write_json(os.path.join(out, "run_meta.json"),
               {"experiment": "fact_conditioned_generation", "dataset": args.dataset,
                "split": args.split, "n_studies": len(pool), "arms": list(arms),
                "adapter": args.adapter, "run_id": run_id})
    lines = [f"# Fact-conditioned generation — {args.dataset}/{args.split}, n={len(pool)}", "",
             "| arm | status | abstention | words | recall | omission | stmt error |",
             "|---|---|---|---|---|---|---|"]
    for arm, b in summary["arms"].items():
        if b.get("status") == "NOT_RUN":
            lines.append(f"| {arm} | NOT_RUN | | | | | |")
            continue
        lines.append(f"| {arm} | {b['status']}{' (diagnostic only)' if b.get('diagnostic_only') else ''}"
                     f" | {b['abstention_rate']} | {b['mean_words']} | {b['finding_recall']}"
                     f" | {b['omission_rate']} | {b['statement_error_rate']} |")
        if "transition_totals" in b:
            lines.append(f"\n- arm F transitions: {b['transition_totals']}; verifier agreement "
                         f"{b['verifier_agreement']}, flag rate {b['verifier_flag_rate']}")
    with open(os.path.join(out, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"[factgen] -> {out}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("m1")
    p1.add_argument("--facts", default=None)
    p3 = sub.add_parser("m3-features")
    p3.add_argument("--dataset", default="mimic_cxr", choices=["mimic_cxr", "iu_xray"])
    p3.add_argument("--limit", type=int, default=60,
                    help="studies per split (Phase-2 correctness runs; Phase 3 "
                         "raises the budget with user approval)")
    p3.add_argument("-g", "--gpu", default=None)
    pl = sub.add_parser("m3-layers", help="layer-wise frozen features for probes (task C)")
    pl.add_argument("--dataset", default="mimic_cxr", choices=["mimic_cxr", "iu_xray"])
    pl.add_argument("--limit", type=int, default=None,
                    help="first N studies PER SPLIT (default 2 without --studies-file; no limit with)")
    pl.add_argument("--pooling", default="mean", choices=["mean", "max"])
    pl.add_argument("--conditions", default="all",
                    help="comma-separated observations for the question-specific features")
    pl.add_argument("--adapter", default=None, help="adapter directory (checkpoint identity)")
    pl.add_argument("--no-question-features", dest="question_features", action="store_false",
                    help="extract only the question-independent stages")
    pl.add_argument("--studies-file", action="append", default=None, metavar="SPLIT=PATH",
                    help="frozen subset manifest of one split (Phase 3A); repeatable; replaces --limit")
    pl.add_argument("--out-name", default=None, help="file name of the cache (default: key-based)")
    pl.add_argument("--reports", action="store_true",
                    help="also generate one report per study (report-derived fact codes)")
    pl.add_argument("--max-new-tokens", type=int, default=128)
    pl.add_argument("-g", "--gpu", default=None)
    p0 = sub.add_parser("m0", help="visual dependency (task B)")
    p0.add_argument("--dataset", default="mimic_cxr", choices=["mimic_cxr", "iu_xray"])
    p0.add_argument("--split", default="val", choices=["val", "test"])
    p0.add_argument("--limit", type=int, default=8, help="first N studies of the split")
    p0.add_argument("--conditions", default=None,
                    help="comma-separated subset of the M0 conditions (default: all)")
    p0.add_argument("--adapter", action="append", default=None,
                    help="checkpoint 'label=path' (repeatable, e.g. step120=<ckpt_dir>); "
                         "default: the base model ('base')")
    p0.add_argument("--text-only-adapter", default=None,
                    help="B6 adapter: evaluated without images as a separate language-prior control")
    p0.add_argument("--no-generate", action="store_true", help="skip free-form report generation")
    p0.add_argument("--no-report-loss", action="store_true", help="skip the reference report loss")
    p0.add_argument("--max-new-tokens", type=int, default=128)
    p0.add_argument("--batch-size", type=int, default=12, help="scored sequences per forward")
    p0.add_argument("--seed", type=int, default=2026)
    p0.add_argument("-g", "--gpu", default=None)
    pg = sub.add_parser("factgen", help="fact-conditioned generation, arms A-F (task G)")
    pg.add_argument("--dataset", default="mimic_cxr", choices=["mimic_cxr", "iu_xray"])
    pg.add_argument("--split", default="val", choices=["val", "test"])
    pg.add_argument("--limit", type=int, default=4, help="first N studies of the split")
    pg.add_argument("--arms", default=None, help="comma-separated subset of the arms (default: all)")
    pg.add_argument("--adapter", default=None)
    pg.add_argument("--allow-oracle-on-test", action="store_true")
    pg.add_argument("-g", "--gpu", default=None)
    args = ap.parse_args()
    return {"m1": m1, "m3-features": m3_features, "m0": m0, "m3-layers": m3_layers,
            "factgen": factgen}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
