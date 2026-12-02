"""Training streams of the counterfactual arms (task F).

An arm is a composition of streams over the same studies:
  report    image(s) -> findings          (B1 stream; `source` selects the text)
  fact_qa   image + question -> answer    (data.fact_qa: eligible cells, class-balanced)
  verify    image + candidate statement -> SUPPORTED / CONTRADICTED / INSUFFICIENT
            (data.verification: targets the label sources justify, balanced by stratum)
  rank_cf   matched positive-negative image pair -> ranking loss (task F)
  align     a group of studies: image-only embeddings vs the fixed statement
            vocabulary (data.alignment)

`compose_streams` is a pure function of (entries, spec, seed): every stream's
size is recorded, in instances AND in image units (a rank item shows two image
sets), so the budgets of two arms can be compared from run_meta.json alone.
Pairs are built within the split of `entries` and never across splits.
"""
from collections import Counter

import numpy as np

from .. import constants as C
from . import alignment as AL
from . import fact_qa as FQ
from . import matched_pairs as MP
from .verification import label_verification_instances, shortcut_audit
from .pair_builder import build_instances, fact_question

RANK = "rank_cf"
ALIGN = AL.KIND
STREAMS = ("report", "fact_qa", "verify", RANK, ALIGN)


def rank_items(pairs, by_study):
    """Pairs -> training items; one per pair, carrying both sides' image paths."""
    out = []
    for p in pairs:
        a, b = by_study[p["positive_study_id"]], by_study[p["negative_study_id"]]
        out.append({"task": RANK, "kind": RANK, "dataset": a.dataset, "split": p["split"],
                    "study_id": a.study_id, "patient_id": a.patient_id,
                    "pair_id": p["pair_id"], "observation": p["observation"],
                    "question": fact_question(p["observation"]),
                    "pos_image_paths": list(a.image_paths), "neg_image_paths": list(b.image_paths),
                    "pos_study_id": a.study_id, "neg_study_id": b.study_id,
                    "pos_patient_id": a.patient_id, "neg_patient_id": b.patient_id,
                    "match": p.get("match", "profile"),
                    "non_target_distance": p["non_target_distance"]})
    return out


def build_rank_stream(entries, per_report, match="profile", seed=2026, observations=None,
                      signatures=None, max_pairs_per_observation=None):
    """Up to `per_report` x n_studies ranking items drawn uniformly from the
    pairs of the requested observations (all with pairs, by default).

    The observations with enough explicit negatives are meant to be chosen from
    TRAIN counts (docs/fact_label_semantics_audit.md §5), never from outcomes.
    """
    by_study = {e.study_id: e for e in entries}
    observations = list(observations) if observations else list(C.CONDITIONS)
    unknown = set(observations) - set(C.CONDITIONS)
    if unknown:
        raise ValueError(f"unknown observations {sorted(unknown)}; choose from {C.CONDITIONS}")
    pool, per_obs = [], {}
    for obs in observations:
        pairs = MP.build_pairs(entries, obs, seed=seed, match=match,
                               max_pairs=max_pairs_per_observation, signatures=signatures)
        MP.validate_pairs(pairs, by_study)
        per_obs[obs] = len(pairs)
        pool += pairs
    pool = sorted(pool, key=lambda p: p["pair_id"])          # input-order independent
    n = min(int(round(float(per_report) * len(entries))), len(pool))
    idx = np.random.default_rng(int(seed)).permutation(len(pool))[:n]
    chosen = [pool[i] for i in sorted(idx)]
    return rank_items(chosen, by_study), {
        "match": match, "n_requested": int(round(float(per_report) * len(entries))),
        "n_rank_items": len(chosen), "pairs_available_by_observation": per_obs,
        "quality": MP.pair_quality(chosen),
        "by_observation": dict(Counter(p["observation"] for p in chosen)),
    }


def image_units(instances):
    """Images shown per instance: a rank item shows both sides of its pair."""
    out = Counter()
    for i in instances:
        kind = i.get("kind") or i["task"]
        out[kind] += (len(i["pos_image_paths"]) + len(i["neg_image_paths"]) if kind == RANK
                      else AL.image_units(i) if kind == ALIGN
                      else len(i.get("image_paths", [])))
    return dict(out)


def compose_streams(entries, spec, seed=2026, signatures=None):
    """Instances of one arm + their exposure summary (see the module docstring).

    spec: {"report": {"source": "full"} | false, "fact_qa": {...} | false,
           "rank_cf": {"per_report", "match", "observations"} | false}
    """
    unknown = set(spec) - set(STREAMS) - {"weights", "report_source"}
    if unknown:
        raise ValueError(f"unknown streams {sorted(unknown)}; choose from {STREAMS}")
    rng = np.random.default_rng(int(seed))
    instances, summary = [], {"streams": {}}
    if spec.get("report", False):
        reports = sorted(build_instances(entries, "report_sft"), key=lambda i: i["study_id"])
        instances += reports
        summary["streams"]["report"] = {"n_instances": len(reports), "source": "full"}
    if spec.get("fact_qa", False):
        fcfg = dict(spec["fact_qa"])
        n = int(round(float(fcfg.get("per_report", 1.0)) * len(entries)))
        qa, s = FQ.sample_balanced(FQ.build_fact_qa_instances(entries), n, rng,
                                   fcfg.get("max_per_study", 2))
        instances += qa
        summary["streams"]["fact_qa"] = s
    if spec.get("verify", False):
        vcfg = dict(spec["verify"])
        n = int(round(float(vcfg.get("per_report", 1.0)) * len(entries)))
        population = label_verification_instances(entries)     # before any sampling
        ver, s = FQ.sample_balanced(population, n, rng, vcfg.get("max_per_study", 2), key="stratum")
        instances += ver
        # the ceiling is a property of the CLAIM TEXTS: measured on the whole
        # population (a small sample repeats almost no claim, which would fake a
        # high ceiling)
        summary["streams"]["verify"] = {**s, "text_shortcut_audit": shortcut_audit(population)}
    if spec.get(ALIGN, False):
        acfg = dict(spec[ALIGN])
        group = int(acfg.get("group_size", 4))
        items = AL.align_items(entries, group_size=group)
        n_images = int(round(float(acfg.get("per_report", 0.5)) * len(entries)))
        n_groups = min(len(items), max(0, n_images // max(2, group)))
        idx = sorted(rng.permutation(len(items))[:n_groups].tolist()) if items else []
        chosen = [items[i] for i in idx]
        instances += chosen
        summary["streams"][ALIGN] = {
            "per_report": acfg.get("per_report", 0.5), "group_size": group,
            "n_groups": len(chosen), "n_groups_available": len(items),
            "n_images": sum(AL.image_units(i) for i in chosen),
            "n_usable_rows": sum(i["n_usable_rows"] for i in chosen),
            "n_positive": sum(i["n_positive"] for i in chosen),
            "n_negative": sum(i["n_negative"] for i in chosen),
            "status": "OK" if chosen else "BLOCKED: no group with a usable negative "
                                         "(no explicit negatives for this split)"}
    if spec.get(RANK, False):
        rcfg = dict(spec[RANK])
        items, s = build_rank_stream(entries, rcfg.get("per_report", 0.25),
                                     rcfg.get("match", "profile"), seed,
                                     rcfg.get("observations"), signatures)
        instances += items
        summary["streams"][RANK] = {"per_report": rcfg.get("per_report", 0.25), **s}
    order = rng.permutation(len(instances))
    instances = [instances[i] for i in order]
    summary["n_instances"] = len(instances)
    summary["image_units"] = image_units(instances)
    summary["by_task"] = dict(Counter(i["task"] for i in instances))
    summary["n_studies"] = len({i["study_id"] for i in instances})
    summary["weights"] = dict(spec.get("weights") or {})
    return instances, summary


__all__ = ["RANK", "ALIGN", "STREAMS", "rank_items", "build_rank_stream", "image_units",
           "compose_streams"]
