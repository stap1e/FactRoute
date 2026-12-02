#!/usr/bin/env python3
"""Phase 3A analysis driver (CPU only): gain decomposition, training-dynamics
tables and figures from the evaluation artifacts (task G), and the endpoint
report blocks (task D). Every number and every figure is computed from files
under <outputs_root>/phase3a/eval/<label>/ and the result cache; nothing is
entered by hand. Outputs are PILOT_ONLY.

  dynamics  all available checkpoints: per-checkpoint levels (A, B, V, accuracy,
            per-observation classification, UNCERTAIN-reference block,
            disturbance including matched_opposite_image, matched-pair
            discrimination D_t / S_t / pairwise accuracy, report generation,
            report loss) on the monitoring population and, where available, on
            the full validation population; paired patient-clustered contrasts
            between consecutive checkpoints and 0 % -> 100 %; seven figures.
"""
import argparse
from collections import Counter
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from factroute import constants as C  # noqa: E402
from factroute.utils.config import load_config, output_root, resolve_paths  # noqa: E402
from factroute.utils.provenance import run_identity, write_json  # noqa: E402
from factroute.analysis import dynamics as DY  # noqa: E402
from factroute.evaluation.nlg_metrics import nlg_metrics  # noqa: E402
from factroute.evaluation.fact_metrics import fact_metrics  # noqa: E402
from factroute.evaluation.clinical_metrics import binarised_prf  # noqa: E402
from factroute.evaluation import visual_dependency as VD  # noqa: E402
from factroute.evaluation import monitor as MN  # noqa: E402
from factroute.evaluation import hallucination_taxonomy as HT  # noqa: E402

LABEL = "PILOT_ONLY"
CONDS = list(DY.CONTROLS) + [DY.CORRECT]
# a free-running generation that stops right after the examination header
# ("Portable AP upright chest film ___ at 10:55 is submitted.")
_HEADER_ONLY = re.compile(r"^(Portable|AP|PA)\b.*? at \d\d:\d\d is submitted\.\s*$", re.S)
HEADER_ONLY_RULE = "starts with Portable / AP / PA and ends with '<clock time> is submitted.'"


def _header_only(text):
    return bool(_HEADER_ONLY.match((text or "").strip()))


def _view_class(views):
    v = {str(x).upper() for x in (views or [])}
    return "AP" if "AP" in v else "PA" if "PA" in v else "OTHER"


def _jsonl(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(float(np.mean(xs)), 5) if xs else None


def _cache_records(cache_dir, digest):
    if not digest:
        return None
    p = os.path.join(cache_dir, digest + ".jsonl")
    return _jsonl(p) if os.path.exists(p) else None


def load_run(eval_dir, label):
    d = os.path.join(eval_dir, label)
    if not os.path.exists(os.path.join(d, "summary.json")):
        return None
    S = json.load(open(os.path.join(d, "summary.json")))
    cache_dir = S.get("cache_dir")
    gens = _cache_records(cache_dir, (S.get("cache", {}).get("generate") or {}).get("digest"))
    clin = _cache_records(cache_dir, (S.get("cache", {}).get("clinical") or {}).get("digest"))
    records = _jsonl(os.path.join(d, "records.jsonl")) or []
    return {"label": label, "summary": S, "records": records,
            "report_losses": _jsonl(os.path.join(d, "report_losses.jsonl")) or [],
            "gens": gens, "clin": clin,
            "studies": sorted({r["study_id"] for r in records} | {g["study_id"] for g in (gens or [])})}


def select(run, studies=None):
    """The same run restricted to a study set (a filter on already computed
    components: no model call)."""
    if studies is None:
        out = dict(run)
        out["pairs"] = VD._pair_rows(out["records"])
        return out
    want = set(studies)
    out = dict(run)
    out["records"] = [r for r in run["records"] if r["study_id"] in want]
    out["pairs"] = VD._pair_rows(out["records"])
    out["report_losses"] = [r for r in run["report_losses"] if r["study_id"] in want]
    if run["gens"] and run["clin"]:
        idx = [i for i, g in enumerate(run["gens"]) if g["study_id"] in want]
        out["gens"] = [run["gens"][i] for i in idx]
        out["clin"] = [run["clin"][i] for i in idx] if len(run["clin"]) == len(run["gens"]) else None
    else:
        out["gens"] = out["clin"] = None
    return out


def _reference_summary(studies, facts_by_study):
    """What the reference reports of `studies` state (definite facts of the sheet)."""
    if not facts_by_study:
        return None
    fs = [facts_by_study[s] for s in studies if s in facts_by_study]
    return {"n_with_facts": len(fs),
            "reference_no_finding_YES": sum(f.get("no_finding") == "YES" for f in fs),
            "reference_other_positive": sum(any(v == "YES" and o != "no_finding" for o, v in f.items()) for f in fs)}


def report_block(run, facts_by_study=None, views_by_study=None):
    """Report-level metrics of a (possibly filtered) run."""
    gens, clin = run["gens"], run["clin"]
    out = {"n_studies": len(gens) if gens else 0}
    if not gens:
        out["status"] = "NOT_AVAILABLE"
        return out
    hyps = [g["prediction"] for g in gens]
    refs = [g["reference"] for g in gens]
    out["mean_words"] = _mean([len(h.split()) for h in hyps])
    out["mean_reference_words"] = _mean([len(r.split()) for r in refs])
    out["abstention_rate"] = _mean([int(VD.is_abstention(h)) for h in hyps])
    # the abstention rule mixes two things: a generation that states nothing (a bare
    # exam header) and a normal report without a rule-parsable condition mention
    words = [len(h.split()) for h in hyps]
    out["abstention_split"] = {
        "shorter_than_10_words": _mean([int(w < 10) for w in words]),
        "shorter_than_min_words": _mean([int(w < VD.MIN_REPORT_WORDS) for w in words]),
        "no_condition_mention_parser": _mean([int(w >= VD.MIN_REPORT_WORDS and VD.is_abstention(h))
                                              for w, h in zip(words, hyps)])}
    out["length_ratio"] = (out["mean_words"] / out["mean_reference_words"]) if out["mean_reference_words"] else None
    out["nlg"] = {k: v for k, v in nlg_metrics(hyps, refs).items() if k in ("bleu_4", "meteor", "rouge_l", "cider", "unavailable")}
    fm = fact_metrics(hyps, refs)
    out["fact_metrics_rule_parsed"] = {k: fm[k] for k in ("condition_f1", "positive_f1", "positive_omission_rate",
                                                          "unsupported_positive_rate", "contradicted_positive_rate")
                                       if k in fm}
    out["fact_metrics_note"] = "rule-parsed agreement with the reference report (unaudited instrument)"
    if clin and len(clin) == len(gens):
        prf = binarised_prf(np.asarray([c["pred"] for c in clin], dtype=int), np.asarray([c["ref"] for c in clin], dtype=int))
        out["chexbert"] = {k: prf[k] for k in ("macro_f1", "micro_f1", "macro_precision", "macro_recall",
                                               "micro_precision", "micro_recall")}
        out["chexbert_per_condition"] = prf.get("per_condition_f1")
    else:
        out["chexbert"] = None
    # post-hoc descriptive block (preregistration addendum A5): how concentrated the
    # free-running outputs are, how many stop after the examination header, and what
    # the reference reports of those studies state
    texts = [h.strip() for h in hyps]
    counts = Counter(texts)
    top = counts.most_common(1)[0]
    hdr = [g["study_id"] for g, t in zip(gens, texts) if _header_only(t)]
    top_st = [g["study_id"] for g, t in zip(gens, texts) if t == top[0]]
    out["concentration"] = {
        "status": "POST_HOC_DESCRIPTIVE",
        "n_distinct_outputs": len(counts),
        "top1_share": top[1] / len(texts), "top1_words": len(top[0].split()),
        "top3_share": sum(k for _, k in counts.most_common(3)) / len(texts),
        "mentions_clear_lungs": _mean([int("lungs are clear" in t.lower()) for t in texts]),
        "header_only": {"n": len(hdr), "share": len(hdr) / len(texts), "rule": HEADER_ONLY_RULE,
                        "studies_by_view": (dict(Counter(_view_class(views_by_study[g["study_id"]]) for g in gens))
                                            if views_by_study else None),
                        "header_only_by_view": (dict(Counter(_view_class(views_by_study[s]) for s in hdr))
                                                if views_by_study else None)},
        "top1_output": {"n": top[1], "words": len(top[0].split()),
                        "references": _reference_summary(top_st, facts_by_study)},
        "header_only_references": _reference_summary(hdr, facts_by_study)}
    return out


def per_observation_classification(records, condition=DY.CORRECT):
    """Per-observation Fact QA classification performance on definite facts."""
    sel = [r for r in records if r["condition"] == condition and r["reference"] in ("YES", "NO")]
    by_obs = {}
    for r in sel:
        by_obs.setdefault(r["observation"], []).append(r)
    out = {}
    for obs in C.CONDITIONS:
        rows = by_obs.get(obs)
        if not rows:
            continue
        n = len(rows)
        pos = [r for r in rows if r["reference"] == "YES"]
        neg = [r for r in rows if r["reference"] == "NO"]
        tp = sum(1 for r in pos if r["answer"] == "YES")
        tn = sum(1 for r in neg if r["answer"] == "NO")
        acc = sum(1 for r in rows if r["answer"] == r["reference"]) / n
        pos_rec = tp / len(pos) if pos else None
        neg_rec = tn / len(neg) if neg else None
        bal_acc = 0.5 * (pos_rec + neg_rec) if (pos_rec is not None and neg_rec is not None) else None
        yes_i = rows[0]["candidates"].index("YES")
        p_yes = [float(r["probabilities"][yes_i]) for r in rows]
        y_bin = [1 if r["reference"] == "YES" else 0 for r in rows]
        undef = []
        if pos and neg:
            auroc = float(roc_auc_score(y_bin, p_yes))
        else:
            auroc = None
            undef.append("auroc: single reference class present")
        if bal_acc is None:
            undef.append("balanced_accuracy: single reference class present")
        out[obs] = {
            "n": n,
            "n_positive": len(pos),
            "n_negative": len(neg),
            "n_patients": len({r["patient_id"] for r in rows}),
            "accuracy": round(acc, 5),
            "majority_class_rate": round(max(len(pos), len(neg)) / n, 5),
            "positive_recall": round(pos_rec, 5) if pos_rec is not None else None,
            "explicit_negative_recall": round(neg_rec, 5) if neg_rec is not None else None,
            "balanced_accuracy": round(bal_acc, 5) if bal_acc is not None else None,
            "auroc_p_yes": round(auroc, 5) if auroc is not None else None,
            "mean_p_yes_pos": _mean([float(r["probabilities"][yes_i]) for r in pos]),
            "mean_p_yes_neg": _mean([float(r["probabilities"][yes_i]) for r in neg]),
            "answer_counts": dict(Counter(r["answer"] for r in rows)),
            "undefined": undef,
        }
    return out


def uncertain_reference_block(records):
    """Separate block for UNCERTAIN-referenced facts (preregistration §7:
    never merged into definite-fact accuracy, V or contrasts)."""
    sel = [r for r in records if r["reference"] == "UNCERTAIN"]
    by_cond = {}
    for c in CONDS:
        sub = [r for r in sel if r["condition"] == c]
        if not sub:
            continue
        ui = sub[0]["candidates"].index("UNCERTAIN")
        p_u = [float(r["probabilities"][ui]) for r in sub]
        lp_u = [float(DY.log_softmax(r["log_prob"])[ui]) for r in sub]
        by_cond[c] = {
            "n": len(sub),
            "n_patients": len({r["patient_id"] for r in sub}),
            "answer_counts": dict(Counter(r["answer"] for r in sub)),
            "uncertain_answer_rate": round(sum(1 for r in sub if r["answer"] == "UNCERTAIN") / len(sub), 5),
            "mean_p_uncertain": _mean(p_u),
            "mean_logp_uncertain_norm": _mean(lp_u),
        }
    return {
        "note": "UNCERTAIN-referenced facts kept strictly separate from definite (YES/NO) facts (preregistration §7)",
        "by_condition": by_cond,
    }


def _report_contrast(run_a, run_b, entries_by_study, n_boot=2000, seed=2026):
    """Paired patient-cluster bootstrap 95% CIs for report-level changes (b - a)."""
    out = {"label0": run_a["label"], "label1": run_b["label"]}
    la = {x["study_id"]: x for x in (run_a["report_losses"] or [])}
    lb = {x["study_id"]: x for x in (run_b["report_losses"] or [])}
    common_l = [s for s in sorted(set(la) & set(lb)) if entries_by_study and s in entries_by_study]
    if common_l:
        pnames = sorted({entries_by_study[s].patient_id for s in common_l})
        pidx = np.array([pnames.index(entries_by_study[s].patient_id) for s in common_l], dtype=int)
        diffs = [lb[s]["loss"] - la[s]["loss"] for s in common_l]
        out["report_loss_diff"] = DY.cluster_mean_ci(diffs, pidx, len(pnames), n_boot, seed)
    if not (run_a["gens"] and run_b["gens"]):
        return out
    ga = {g["study_id"]: g for g in run_a["gens"]}
    gb = {g["study_id"]: g for g in run_b["gens"]}
    ca = {g["study_id"]: c for g, c in zip(run_a["gens"], run_a["clin"] or [])} if run_a["clin"] else {}
    cb = {g["study_id"]: c for g, c in zip(run_b["gens"], run_b["clin"] or [])} if run_b["clin"] else {}
    common = [s for s in sorted(set(ga) & set(gb)) if entries_by_study and s in entries_by_study]
    if not common:
        return out
    pnames = sorted({entries_by_study[s].patient_id for s in common})
    pidx = np.array([pnames.index(entries_by_study[s].patient_id) for s in common], dtype=int)
    W = DY._cluster_weights(pidx, len(pnames), n_boot, seed)
    w_diff = [len(gb[s]["prediction"].split()) - len(ga[s]["prediction"].split()) for s in common]
    ab_diff = [int(VD.is_abstention(gb[s]["prediction"])) - int(VD.is_abstention(ga[s]["prediction"])) for s in common]
    out["n_studies"] = len(common)
    out["n_patients"] = len(pnames)
    out["mean_words_diff"] = DY.cluster_mean_ci(w_diff, pidx, len(pnames), n_boot, seed, weights=W)
    out["abstention_rate_diff"] = DY.cluster_mean_ci(ab_diff, pidx, len(pnames), n_boot, seed, weights=W)
    ra, rb = report_block(run_a), report_block(run_b)
    out["nlg_point_diff"] = {
        k: round(rb["nlg"][k] - ra["nlg"][k], 5)
        for k in ("bleu_4", "meteor", "rouge_l", "cider")
        if isinstance(ra.get("nlg", {}).get(k), (int, float)) and isinstance(rb.get("nlg", {}).get(k), (int, float))
    }
    out["rule_parsed_fact_point_diff"] = {
        k: round(rb["fact_metrics_rule_parsed"][k] - ra["fact_metrics_rule_parsed"][k], 5)
        for k in ("condition_f1", "positive_f1", "positive_omission_rate", "unsupported_positive_rate")
        if isinstance(ra.get("fact_metrics_rule_parsed", {}).get(k), (int, float))
        and isinstance(rb.get("fact_metrics_rule_parsed", {}).get(k), (int, float))
    }
    if all(s in ca and s in cb for s in common):
        pa = np.asarray([ca[s]["pred"] for s in common], dtype=int)
        pb = np.asarray([cb[s]["pred"] for s in common], dtype=int)
        rf = np.asarray([ca[s]["ref"] for s in common], dtype=int)
        prf_a = binarised_prf(pa, rf)
        prf_b = binarised_prf(pb, rf)
        # post-hoc (addendum A5): the same point differences without the studies whose
        # output stops after the examination header in either checkpoint
        hdr = [i for i, s in enumerate(common) if _header_only(ga[s]["prediction"]) or _header_only(gb[s]["prediction"])]
        keep = [i for i in range(len(common)) if i not in set(hdr)]
        prf_a0, prf_b0 = binarised_prf(pa[keep], rf[keep]), binarised_prf(pb[keep], rf[keep])
        out["chexbert_diff_without_header_only"] = {
            "status": "POST_HOC_DESCRIPTIVE", "n_excluded": len(hdr), "n_studies": len(keep),
            "macro_f1": float(prf_b0["macro_f1"] - prf_a0["macro_f1"]),
            "micro_f1": float(prf_b0["micro_f1"] - prf_a0["micro_f1"])}
        from factroute.evaluation.clinical_metrics import MAIN_OBSERVATIONS

        def _prf_from_counts(tp_c, fp_c, fn_c):
            denom = 2.0 * tp_c + fp_c + fn_c
            with np.errstate(divide="ignore", invalid="ignore"):
                f1_c = np.where(denom > 0, 2.0 * tp_c / denom, 0.0)
            macro = np.mean(f1_c, axis=-1)
            tp_s, fp_s, fn_s = tp_c.sum(axis=-1), fp_c.sum(axis=-1), fn_c.sum(axis=-1)
            md = 2.0 * tp_s + fp_s + fn_s
            micro = np.where(md > 0, 2.0 * tp_s / md, 0.0)
            return macro, micro

        used_names = list((prf_a.get("per_condition_f1") or {}).keys()) or list(MAIN_OBSERVATIONS)
        used_cols = [C.CONDITIONS.index(c) for c in used_names]
        pa_b, pb_b, rf_b = (pa[:, used_cols] == 1), (pb[:, used_cols] == 1), (rf[:, used_cols] == 1)
        K, P = len(used_cols), len(pnames)
        tp_a_p = np.zeros((P, K)); fp_a_p = np.zeros((P, K)); fn_a_p = np.zeros((P, K))
        tp_b_p = np.zeros((P, K)); fp_b_p = np.zeros((P, K)); fn_b_p = np.zeros((P, K))
        for k in range(K):
            tp_a_p[:, k] = np.bincount(pidx, weights=(pa_b[:, k] & rf_b[:, k]).astype(float), minlength=P)
            fp_a_p[:, k] = np.bincount(pidx, weights=(pa_b[:, k] & ~rf_b[:, k]).astype(float), minlength=P)
            fn_a_p[:, k] = np.bincount(pidx, weights=(~pa_b[:, k] & rf_b[:, k]).astype(float), minlength=P)
            tp_b_p[:, k] = np.bincount(pidx, weights=(pb_b[:, k] & rf_b[:, k]).astype(float), minlength=P)
            fp_b_p[:, k] = np.bincount(pidx, weights=(pb_b[:, k] & ~rf_b[:, k]).astype(float), minlength=P)
            fn_b_p[:, k] = np.bincount(pidx, weights=(~pb_b[:, k] & rf_b[:, k]).astype(float), minlength=P)
        mac_a, mic_a = _prf_from_counts(W @ tp_a_p, W @ fp_a_p, W @ fn_a_p)
        mac_b, mic_b = _prf_from_counts(W @ tp_b_p, W @ fp_b_p, W @ fn_b_p)
        dmac, dmic = mac_b - mac_a, mic_b - mic_a
        out["chexbert_macro_f1_diff"] = {
            "mean": float(prf_b["macro_f1"] - prf_a["macro_f1"]),
            "ci95": [float(np.nanpercentile(dmac, 2.5)), float(np.nanpercentile(dmac, 97.5))],
            "n_studies": len(common), "n_patients": P, "n_boot": int(len(W)),
        }
        out["chexbert_micro_f1_diff"] = {
            "mean": float(prf_b["micro_f1"] - prf_a["micro_f1"]),
            "ci95": [float(np.nanpercentile(dmic, 2.5)), float(np.nanpercentile(dmic, 97.5))],
            "n_studies": len(common), "n_patients": P, "n_boot": int(len(W)),
        }
    return out


def analyse_population(runs, steps, studies, name, n_boot, seed, entries_by_study=None, gen_runs=None):
    """All per-checkpoint blocks and contrasts for one population.

    gen_runs: {label: run} of dedicated report-generation runs on the SAME study
    subset (identical decoding batches at every checkpoint); when present their
    generations replace the endpoint run's generations for this population."""
    recs = {lb: select(runs[lb], studies)["records"] for lb in runs}
    fs = DY.FactSet(recs, CONDS)
    out = {"population": name, "n_studies": len(studies) if studies else None,
           "n_facts": fs.n, "n_patients": len(fs.patients), "facts_dropped_incomplete": fs.n_dropped,
           "n_observations": len(fs.observations), "per_reference": {r: int((fs.reference == r).sum()) for r in fs.references},
           "bootstrap": {"unit": "patient", "n_boot": n_boot, "seed": seed, "interval": "95 % percentile"},
           "checkpoints": {}}
    selected_runs = {}
    # reference facts and view position per study (for the post-hoc concentration block)
    facts_by_study, views_by_study = {}, ({} if entries_by_study else None)
    for lb in runs:
        r = select(runs[lb], studies)
        if gen_runs and lb in gen_runs and gen_runs[lb]["gens"]:
            g = select(gen_runs[lb], studies)
            r["gens"], r["clin"] = g["gens"], g["clin"]
            r["report_source"] = f"dedicated generation run {lb}_monitorgen"
        selected_runs[lb] = r
        for rec in r["records"]:
            if rec["condition"] == DY.CORRECT:
                facts_by_study.setdefault(rec["study_id"], {})[rec["observation"]] = rec["reference"]
        if views_by_study is not None:
            for g in r["gens"] or []:
                if g["study_id"] in entries_by_study:
                    views_by_study[g["study_id"]] = entries_by_study[g["study_id"]].views
    for lb, r in selected_runs.items():
        pdisc = DY.pair_discrimination(r["records"], n_boot=n_boot, seed=seed)
        blk = {"fraction_of_training": steps[lb], "records": len(r["records"]),
               "report_source": r.get("report_source", "this run's generation"),
               "accuracy": {c: fs.accuracy(lb, c, n_boot=n_boot, seed=seed) for c in CONDS},
               "accuracy_by_reference": {c: fs.strata(lambda m, c=c: fs.accuracy(lb, c, m, n_boot, seed)) for c in CONDS},
               "per_observation_classification": {
                   c: per_observation_classification(r["records"], condition=c) for c in CONDS},
               "uncertain_reference_facts": uncertain_reference_block(r["records"]),
               "levels": {c: fs.level(lb, c, n_boot=n_boot, seed=seed) for c in DY.CONTROLS},
               "levels_raw_loglik": {c: fs.level(lb, c, kind="logp_raw", n_boot=n_boot, seed=seed)["V"] for c in DY.CONTROLS},
               # descriptive supplement in probability units: A, B, V as mean p(reference)
               "levels_probability": {c: fs.level(lb, c, kind="p_ref", n_boot=n_boot, seed=seed) for c in DY.CONTROLS},
               # accuracy-based image advantage: acc(correct image) - acc(control); free of the answer
               # sharpness that the log-likelihood and probability units carry
               "accuracy_advantage": {c: fs.level(lb, c, kind="correct", n_boot=n_boot, seed=seed)["V"] for c in DY.CONTROLS},
               "V_probability_by_reference": {c: fs.strata(lambda m, c=c: fs.level(lb, c, kind="p_ref", mask=m, n_boot=n_boot, seed=seed)["V"])
                                              for c in DY.CONTROLS},
               "V_by_reference": {c: fs.strata(lambda m, c=c: fs.level(lb, c, mask=m, n_boot=n_boot, seed=seed)["V"])
                                  for c in DY.CONTROLS},
               "V_per_observation": {c: fs.per_observation(lambda m, c=c: fs.level(lb, c, mask=m, n_boot=n_boot, seed=seed)["V"])
                                     for c in DY.CONTROLS},
               "disturbance": {c: DY.disturbance(r["records"], c, n_boot, seed, kind="p_yes") for c in DY.ALL_CONTROLS},
               "disturbance_logp_norm": {c: DY.disturbance(r["records"], c, n_boot, seed, kind="logp_yes_norm")
                                         for c in DY.ALL_CONTROLS},
               "disturbance_matched_by_target": DY.disturbance_per_group(
                   r["records"], DY.MATCHED_OPPOSITE, group_by="target", n_boot=n_boot, seed=seed, kind="p_yes"),
               "disturbance_matched_by_observation": DY.disturbance_per_group(
                   r["records"], DY.MATCHED_OPPOSITE, group_by="observation", n_boot=n_boot, seed=seed, kind="p_yes"),
               "disturbance_matched_logp_by_target": DY.disturbance_per_group(
                   r["records"], DY.MATCHED_OPPOSITE, group_by="target", n_boot=n_boot, seed=seed, kind="logp_yes_norm"),
               "pair_discrimination": pdisc,
               "sensitivity": DY.sensitivity(r["pairs"], DY.clusters_of_pairs(r["records"]), n_boot, seed)
               if r["pairs"] else {"mean": None, "n_pairs": 0},
               "sensitivity_per_observation": {},
               "report": report_block(r, facts_by_study, views_by_study),
               "report_loss": ({"n_studies": len(r["report_losses"]),
                                "mean_loss_per_instance": _mean([x["loss"] for x in r["report_losses"]]),
                                "token_weighted_loss": (sum(x["loss"] * x["sup_tokens"] for x in r["report_losses"]) /
                                                        sum(x["sup_tokens"] for x in r["report_losses"]))
                                if r["report_losses"] and sum(x["sup_tokens"] for x in r["report_losses"]) else None}
                               if r["report_losses"] else {"status": "NOT_AVAILABLE"}),
               "fact_calibration_correct_image": MN.fact_calibration(r["records"]),
               "hallucination_taxonomy": (HT.aggregate([HT.hallucination_taxonomy(g["prediction"], entries_by_study[g["study_id"]])
                                                        for g in r["gens"] if g["study_id"] in entries_by_study])
                                          if r["gens"] and entries_by_study else None),
               "hallucination_taxonomy_note": "rule-parsed statements against the reference report (unaudited instrument)",
               "timing_seconds": r["summary"].get("timing")}
        if r["pairs"]:
            cl = DY.clusters_of_pairs(r["records"])
            by_obs = {}
            for p in r["pairs"]:
                by_obs.setdefault(p["observation"], []).append(p)
            blk["sensitivity_per_observation"] = {o: DY.sensitivity(ps, cl, n_boot, seed) for o, ps in sorted(by_obs.items())}
            # descriptive supplement only: the pairs are chained through shared patients
            # into few connected components, which makes the clustered interval very coarse
            blk["sensitivity_pair_level_unclustered"] = DY.sensitivity(
                r["pairs"], {p["pair_id"]: p["pair_id"] for p in r["pairs"]}, n_boot, seed)
        out["checkpoints"][lb] = blk
    order = sorted(runs, key=lambda lb: steps[lb])
    out["contrasts"] = []
    out["contrasts_probability"] = []      # same contrasts in probability units (descriptive)
    out["pair_discrimination_contrasts"] = []
    out["disturbance_contrasts"] = []
    out["report_contrasts"] = []
    pairs = list(zip(order[:-1], order[1:])) + ([(order[0], order[-1])] if len(order) > 2 else [])
    for a, b in pairs:
        for c in DY.CONTROLS:
            con = fs.contrast(a, b, c, n_boot=n_boot, seed=seed)
            con["dV_by_reference"] = fs.strata(lambda m, c=c, a=a, b=b: fs.contrast(a, b, c, mask=m, n_boot=n_boot, seed=seed)["dV"])
            con["dV_per_observation"] = fs.per_observation(
                lambda m, c=c, a=a, b=b: fs.contrast(a, b, c, mask=m, n_boot=n_boot, seed=seed)["dV"])
            con["d_accuracy_correct_image"] = fs.contrast(a, b, c, kind="correct")["dA"]
            con["d_accuracy_control"] = fs.contrast(a, b, c, kind="correct")["dB"]
            con["d_accuracy_advantage"] = fs.contrast(a, b, c, kind="correct")["dV"]
            out["contrasts"].append(con)
        pcon = DY.pair_discrimination_contrast(selected_runs[a]["records"], selected_runs[b]["records"],
                                               n_boot=n_boot, seed=seed)
        out["pair_discrimination_contrasts"].append({"label0": a, "label1": b, **pcon})
        dcon = {"label0": a, "label1": b,
                "p_yes": {c: DY.disturbance_contrast(selected_runs[a]["records"], selected_runs[b]["records"],
                                                     c, n_boot=n_boot, seed=seed, kind="p_yes")
                          for c in DY.ALL_CONTROLS},
                "logp_yes_norm": {c: DY.disturbance_contrast(selected_runs[a]["records"], selected_runs[b]["records"],
                                                             c, n_boot=n_boot, seed=seed, kind="logp_yes_norm")
                                  for c in DY.ALL_CONTROLS}}
        out["contrasts_probability"].append({
            "label0": a, "label1": b,
            **{c: fs.contrast(a, b, c, kind="p_ref", n_boot=n_boot, seed=seed) for c in DY.CONTROLS}})
        out["disturbance_contrasts"].append(dcon)
        out["report_contrasts"].append(_report_contrast(selected_runs[a], selected_runs[b],
                                                        entries_by_study, n_boot=n_boot, seed=seed))
    return out, fs


# ------------------------------------------------------------------- figures
def _plots(res_mon, res_end, steps, fig_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(fig_dir, exist_ok=True)
    made = []

    def series(res, getter):
        xs, m, lo, hi, ns = [], [], [], [], []
        for lb, blk in sorted(res["checkpoints"].items(), key=lambda kv: steps[kv[0]]):
            v = getter(blk)
            if v is None or (v.get("mean", v.get("macro")) is None):
                continue
            point = v.get("mean", v.get("macro"))
            xs.append(steps[lb]); m.append(point); ns.append(v.get("n", v.get("n_pairs", v.get("n_observations"))))
            if v.get("ci95"):
                lo.append(v["ci95"][0]); hi.append(v["ci95"][1])
            else:
                lo.append(point); hi.append(point)
        return np.array(xs), np.array(m), np.array(lo), np.array(hi), ns

    def panel(ax, res, getter, title, ylabel, **kw):
        xs, m, lo, hi, ns = series(res, getter)
        if len(xs) == 0:
            ax.text(0.5, 0.5, "NOT_MEASURED", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(title)
            return
        ax.errorbar(xs, m, yerr=[m - lo, hi - m], marker="o", capsize=3, **kw)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xlabel("fraction of the one-epoch pilot (optimizer steps / 1,250)")
        ax.set_ylabel(ylabel)
        if title:
            ax.set_title(f"{title}\nn = {ns[-1]}, {res['n_patients']} patients (monitoring population)")
        ax.grid(alpha=0.3)

    def save(fig, name, note):
        fig.text(0.99, -0.03, "PILOT_ONLY — " + note, ha="right", va="top", fontsize=7, color="0.4")
        fig.set_layout_engine("constrained")        # keeps the overall title off the panel titles
        p = os.path.join(fig_dir, name)
        fig.savefig(p, dpi=160, bbox_inches="tight")
        plt.close(fig)
        made.append(os.path.basename(name))

    # 1 report generation performance
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    panel(axes[0], res_mon, lambda b: _prf(b, "chexbert", "macro_f1"), "CheXbert macro-F1 (5 main observations)", "F1")
    panel(axes[1], res_mon, lambda b: _prf(b, "chexbert", "micro_f1"), "CheXbert micro-F1", "F1")
    panel(axes[2], res_mon, lambda b: _scalar(b, ("report", "fact_metrics_rule_parsed", "positive_f1")),
          "rule-parsed positive F1 vs reference (unaudited parser)", "F1")
    fig.suptitle("Report generation performance along training (monitoring population)")
    save(fig, "fig1_report_generation.png", "agreement with the reference report, not image truth")

    # 2 fact QA performance
    fig, ax = plt.subplots(figsize=(6, 4))
    for c in CONDS:
        panel(ax, res_mon, lambda b, c=c: b["accuracy"][c], "", "accuracy", label=c)
    ax.legend(fontsize=8)
    last_lb = sorted(res_mon["checkpoints"], key=lambda l: steps[l])[-1]
    ax.set_title("Fact QA accuracy on definite facts (reference YES / NO)\n"
                 f"n = {res_mon['checkpoints'][last_lb]['accuracy']['correct_image']['n']} facts, "
                 f"{res_mon['n_patients']} patients (monitoring population)")
    save(fig, "fig2_fact_qa.png", "reference labels are report-derived")

    # 3 correct-image likelihood
    fig, ax = plt.subplots(figsize=(6, 4))
    panel(ax, res_mon, lambda b: b["levels"]["no_image"]["A"], "", "A_t = mean log p(reference | correct image)")
    ax.set_title("Correct-image likelihood of the reference answer\n"
                 f"n = {res_mon['checkpoints'][last_lb]['levels']['no_image']['A']['n']} facts, "
                 f"{res_mon['n_patients']} patients (monitoring population)")
    save(fig, "fig3_correct_image_likelihood.png", "log-softmax over YES / NO / UNCERTAIN")

    # 4 control likelihoods
    fig, ax = plt.subplots(figsize=(6, 4))
    for c in DY.CONTROLS:
        panel(ax, res_mon, lambda b, c=c: b["levels"][c]["B"], "", "B_t", label=c)
    ax.legend(fontsize=8)
    ax.set_title("Control-input likelihood of the reference answer\n"
                 f"n = {res_mon['checkpoints'][last_lb]['levels']['no_image']['B']['n']} facts, "
                 f"{res_mon['n_patients']} patients (monitoring population)")
    save(fig, "fig4_control_likelihood.png", "no-image and constant-image inputs are out of distribution")

    # 5 visual contribution
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for c in DY.CONTROLS:
        panel(axes[0], res_mon, lambda b, c=c: b["levels"][c]["V"], "", "V_t = A_t - B_t", label=c)
        panel(axes[1], res_mon, lambda b, c=c: b["levels"][c]["V_macro"], "", "macro over observations", label=c)
    axes[0].legend(fontsize=8); axes[1].legend(fontsize=8)
    axes[0].set_title("Visual contribution, micro (pooled facts)")
    axes[1].set_title("Visual contribution, macro (mean over observations)")
    fig.suptitle("Visual contribution estimates along training (monitoring population)")
    save(fig, "fig5_visual_contribution.png", "algebraic difference, not causal mediation or mutual information")

    # 6 matched-image sensitivity
    fig, ax = plt.subplots(figsize=(6, 4))
    panel(ax, res_mon, lambda b: b["sensitivity"], "", "mean p(YES | positive image) - p(YES | negative image)")
    last = res_mon["checkpoints"][last_lb]
    ax.set_title("Target-specific sensitivity on matched opposite-fact pairs\n"
                 f"n = {last['sensitivity'].get('n_pairs')} pairs, {last['sensitivity'].get('n_clusters')} patient clusters")
    save(fig, "fig6_matched_sensitivity.png", "observational match, not a causal counterfactual")

    # 7 matched-pair log-prob discrimination D_t, pairwise accuracy, and non-target disturbance
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    panel(axes[0], res_mon, lambda b: (b["pair_discrimination"]["overall"] or {}).get("D_logp_norm"),
          "Log-prob discrimination D_t", "mean log p(YES|I+) - log p(YES|I-)")
    panel(axes[1], res_mon, lambda b: (b["pair_discrimination"]["overall"] or {}).get("pairwise_accuracy_tie_half"),
          "Pairwise discrimination accuracy", "accuracy (ties = 0.5)")
    panel(axes[2], res_mon, lambda b: b["disturbance"].get(DY.MATCHED_OPPOSITE),
          "Matched-pair non-target disturbance", "mean |p(YES|I) - p(YES|I_match)|")
    fig.suptitle("Matched-pair discrimination & non-target disturbance along training (monitoring population)")
    save(fig, "fig7_matched_discrimination_and_disturbance.png", "exploratory; observational match, not causal")
    return made


def _scalar(blk, path):
    cur = blk
    for k in path:
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return {"mean": cur, "ci95": None, "n": blk["report"].get("n_studies")} if isinstance(cur, (int, float)) else None


def _prf(blk, key, field):
    v = (blk.get("report") or {}).get(key)
    return {"mean": v[field], "ci95": None, "n": blk["report"].get("n_studies")} if isinstance(v, dict) and v.get(field) is not None else None


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    pd = sub.add_parser("dynamics")
    pd.add_argument("--labels", required=True, help="comma-separated checkpoint labels, e.g. step0000,step0313,...")
    pd.add_argument("--steps", required=True, help="comma-separated optimizer steps in the same order")
    pd.add_argument("--total-steps", type=int, default=1250)
    pd.add_argument("--monitor-manifest", default=None)
    pd.add_argument("--n-boot", type=int, default=2000)
    pd.add_argument("--seed", type=int, default=2026)
    pd.add_argument("--out-tag", default="")
    args = ap.parse_args()
    cfg = resolve_paths(load_config("configs/datasets/mimic_cxr.yaml"))
    root = os.path.join(output_root(cfg), "phase3a")
    eval_dir = os.path.join(root, "eval")
    labels = args.labels.split(",")
    steps = {lb: int(s) / args.total_steps for lb, s in zip(labels, args.steps.split(","))}
    runs = {}
    missing = []
    for lb in labels:
        r = load_run(eval_dir, lb)
        if r is None:
            missing.append(lb)
        else:
            runs[lb] = r
    if missing:
        print(f"[dynamics] NOT_RUN (no evaluation yet): {missing}")
    studies = None
    if args.monitor_manifest:
        from factroute.data import subsets as SB
        rows, sha = SB.read_manifest(args.monitor_manifest)
        studies = sorted(r["study_id"] for r in rows)
    from factroute.data.manifests import load_manifest
    from factroute.utils.config import processed_dir
    entries_by_study = {e.study_id: e for e in load_manifest(processed_dir(cfg, "mimic_cxr"), "val")}
    gen_runs = {}
    for lb in runs:
        g = load_run(eval_dir, lb + "_monitorgen")
        if g is not None:
            gen_runs[lb] = g
    res_mon, fs_mon = analyse_population(runs, steps, studies, "monitoring_subset", args.n_boot, args.seed,
                                         entries_by_study, gen_runs=gen_runs)
    full_labels = [lb for lb in runs if runs[lb]["summary"].get("n_studies", 0) > (len(studies) if studies else 0)]
    res_end, fs_end = (analyse_population({lb: runs[lb] for lb in full_labels}, steps, None, "full_validation",
                                          args.n_boot, args.seed, entries_by_study) if len(full_labels) >= 1 else (None, None))
    out = {"label": LABEL, "monitor_manifest_sha256": sha if args.monitor_manifest else None,
           "monitoring": res_mon, "endpoint": res_end,
           **run_identity("configs/datasets/mimic_cxr.yaml", cfg, cfg["repo_root"])}
    mdir = os.path.join(root, "metrics")
    os.makedirs(mdir, exist_ok=True)
    tag = f"_{args.out_tag}" if args.out_tag else ""
    write_json(os.path.join(mdir, f"dynamics{tag}.json"), out)
    figs = _plots(res_mon, res_end, steps, os.path.join(root, "figures"))
    print(f"[dynamics] monitoring population: {res_mon['n_facts']} facts, {res_mon['n_patients']} patients, "
          f"{len(res_mon['checkpoints'])} checkpoints; endpoint population: "
          f"{res_end['n_facts'] if res_end else None} facts")
    for lb in sorted(runs, key=lambda l: steps[l]):
        b = res_mon["checkpoints"][lb]
        acc = b["accuracy"]["correct_image"]
        D_m = (b["pair_discrimination"]["overall"].get("D_logp_norm") or {}).get("mean")
        d_nt = (b["disturbance"].get(DY.MATCHED_OPPOSITE) or {}).get("mean")
        print(f"  {lb} ({steps[lb]:.2f}): acc(correct) {acc['mean']:.4f} CI95 {acc['ci95']} | "
              + " | ".join(f"V[{c}] {b['levels'][c]['V']['mean']:.3f}" for c in DY.CONTROLS)
              + f" | S {b['sensitivity'].get('mean')} | D_logp {D_m} | D_nt(matched) {d_nt}")
    print(f"[dynamics] figures: {figs}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

