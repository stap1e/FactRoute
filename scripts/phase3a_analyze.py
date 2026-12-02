#!/usr/bin/env python3
"""Phase 3A analysis driver (CPU only): gain decomposition, training-dynamics
tables and figures from the evaluation artifacts (task G), and the endpoint
report blocks (task D). Every number and every figure is computed from files
under <outputs_root>/phase3a/eval/<label>/ and the result cache; nothing is
entered by hand. Outputs are PILOT_ONLY.

  dynamics  all available checkpoints: per-checkpoint levels (A, B, V, accuracy,
            disturbance, matched-pair sensitivity, report generation, report
            loss) on the monitoring population and, where available, on the full
            validation population; paired contrasts between consecutive
            checkpoints and 0 % -> 100 %; six figures.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np  # noqa: E402

from factroute.utils.config import load_config, output_root, path_for, resolve_paths  # noqa: E402
from factroute.utils.provenance import run_identity, write_json  # noqa: E402
from factroute.utils import result_cache as RC  # noqa: E402
from factroute.analysis import dynamics as DY  # noqa: E402
from factroute.evaluation.nlg_metrics import nlg_metrics  # noqa: E402
from factroute.evaluation.fact_metrics import fact_metrics  # noqa: E402
from factroute.evaluation.clinical_metrics import binarised_prf  # noqa: E402
from factroute.evaluation import visual_dependency as VD  # noqa: E402
from factroute.evaluation import monitor as MN  # noqa: E402
from factroute.evaluation import hallucination_taxonomy as HT  # noqa: E402

LABEL = "PILOT_ONLY"
CONDS = list(DY.CONTROLS) + [DY.CORRECT]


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
    # pairs are rebuilt from the FILTERED records: exactly the rows a run on this subset would hold
    out["pairs"] = VD._pair_rows(out["records"])
    out["report_losses"] = [r for r in run["report_losses"] if r["study_id"] in want]
    if run["gens"] and run["clin"]:
        idx = [i for i, g in enumerate(run["gens"]) if g["study_id"] in want]
        out["gens"] = [run["gens"][i] for i in idx]
        out["clin"] = [run["clin"][i] for i in idx] if len(run["clin"]) == len(run["gens"]) else None
    else:
        out["gens"] = out["clin"] = None
    return out


def report_block(run):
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
        out["chexbert_per_condition"] = prf.get("per_condition")
    else:
        out["chexbert"] = None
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
    for lb in runs:
        r = select(runs[lb], studies)
        if gen_runs and lb in gen_runs and gen_runs[lb]["gens"]:
            g = select(gen_runs[lb], studies)
            r["gens"], r["clin"] = g["gens"], g["clin"]
            r["report_source"] = f"dedicated generation run {lb}_monitorgen"
        blk = {"fraction_of_training": steps[lb], "records": len(r["records"]),
               "report_source": r.get("report_source", "this run's generation"),
               "accuracy": {c: fs.accuracy(lb, c, n_boot=n_boot, seed=seed) for c in CONDS},
               "accuracy_by_reference": {c: fs.strata(lambda m, c=c: fs.accuracy(lb, c, m, n_boot, seed)) for c in CONDS},
               "levels": {c: fs.level(lb, c, n_boot=n_boot, seed=seed) for c in DY.CONTROLS},
               "levels_raw_loglik": {c: fs.level(lb, c, kind="logp_raw", n_boot=n_boot, seed=seed)["V"] for c in DY.CONTROLS},
               "V_by_reference": {c: fs.strata(lambda m, c=c: fs.level(lb, c, mask=m, n_boot=n_boot, seed=seed)["V"])
                                  for c in DY.CONTROLS},
               "V_per_observation": {c: fs.per_observation(lambda m, c=c: fs.level(lb, c, mask=m, n_boot=n_boot, seed=seed)["V"])
                                     for c in DY.CONTROLS},
               "disturbance": {c: DY.disturbance(r["records"], c, n_boot, seed) for c in DY.CONTROLS},
               "sensitivity": DY.sensitivity(r["pairs"], DY.clusters_of_pairs(r["records"]), n_boot, seed)
               if r["pairs"] else {"mean": None, "n_pairs": 0},
               "sensitivity_per_observation": {},
               "report": report_block(r),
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
        out["checkpoints"][lb] = blk
    order = sorted(runs, key=lambda lb: steps[lb])
    out["contrasts"] = []
    pairs = list(zip(order[:-1], order[1:])) + ([(order[0], order[-1])] if len(order) > 2 else [])
    for a, b in pairs:
        for c in DY.CONTROLS:
            con = fs.contrast(a, b, c, n_boot=n_boot, seed=seed)
            con["dV_by_reference"] = fs.strata(lambda m, c=c, a=a, b=b: fs.contrast(a, b, c, mask=m, n_boot=n_boot, seed=seed)["dV"])
            con["dV_per_observation"] = fs.per_observation(
                lambda m, c=c, a=a, b=b: fs.contrast(a, b, c, mask=m, n_boot=n_boot, seed=seed)["dV"])
            con["d_accuracy_correct_image"] = fs.contrast(a, b, c, kind="correct")["dA"]
            con["d_accuracy_control"] = fs.contrast(a, b, c, kind="correct")["dB"]
            out["contrasts"].append(con)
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
            xs.append(steps[lb]); m.append(point); ns.append(v.get("n"))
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
        ax.set_title(f"{title}\nn = {ns[-1]} facts, {res['n_patients']} patients (monitoring population: 500 studies)")
        ax.grid(alpha=0.3)

    def save(fig, name, note):
        fig.text(0.99, 0.005, "PILOT_ONLY — " + note, ha="right", va="bottom", fontsize=7, color="0.4")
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
    ax.set_title("Fact QA accuracy on definite facts (reference YES / NO)\n"
                 f"n = {res_mon['checkpoints'][sorted(res_mon['checkpoints'], key=lambda l: steps[l])[-1]]['accuracy']['correct_image']['n']} facts, "
                 f"{res_mon['n_patients']} patients (monitoring population)")
    save(fig, "fig2_fact_qa.png", "reference labels are report-derived")

    # 3 correct-image likelihood
    fig, ax = plt.subplots(figsize=(6, 4))
    panel(ax, res_mon, lambda b: b["levels"]["no_image"]["A"], "", "A_t = mean log p(reference | correct image)")
    ax.set_title("Correct-image likelihood of the reference answer\n"
                 f"n = {res_mon['checkpoints'][sorted(res_mon['checkpoints'], key=lambda l: steps[l])[-1]]['levels']['no_image']['A']['n']} facts, "
                 f"{res_mon['n_patients']} patients (monitoring population)")
    save(fig, "fig3_correct_image_likelihood.png", "log-softmax over YES / NO / UNCERTAIN")

    # 4 control likelihoods
    fig, ax = plt.subplots(figsize=(6, 4))
    for c in DY.CONTROLS:
        panel(ax, res_mon, lambda b, c=c: b["levels"][c]["B"], "", "B_t", label=c)
    ax.legend(fontsize=8)
    ax.set_title("Control-input likelihood of the reference answer\n"
                 f"n = {res_mon['checkpoints'][sorted(res_mon['checkpoints'], key=lambda l: steps[l])[-1]]['levels']['no_image']['B']['n']} facts, "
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
    last = res_mon["checkpoints"][sorted(res_mon["checkpoints"], key=lambda l: steps[l])[-1]]
    ax.set_title("Target-specific sensitivity on matched opposite-fact pairs\n"
                 f"n = {last['sensitivity'].get('n_pairs')} pairs, {last['sensitivity'].get('n_clusters')} patient clusters")
    save(fig, "fig6_matched_sensitivity.png", "observational match, not a causal counterfactual")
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
                                          args.n_boot, args.seed, entries_by_study) if len(full_labels) >= 1 else None)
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
        print(f"  {lb} ({steps[lb]:.2f}): acc(correct) {acc['mean']:.4f} CI95 {acc['ci95']} | "
              + " | ".join(f"V[{c}] {b['levels'][c]['V']['mean']:.3f}" for c in DY.CONTROLS)
              + f" | S {b['sensitivity'].get('mean')}")
    print(f"[dynamics] figures: {figs}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
