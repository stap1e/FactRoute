"""Context-conditioned Fact QA, matched B2/B2-Ctx builders, visual target helpers,
and automated leakage/balance auditing (Phase 3B Algorithms A & B).

Design guarantees:
  1. Matched exposure: `build_matched_qa_streams` draws ONE deterministic
     class-balanced, study-capped Fact QA pool from training entries and emits
     BOTH ordinary `B2` (`fact_prediction`) and context-conditioned `B2-Ctx`
     (`context_fact_qa`) over the EXACT same (study_id, condition, target) tuples.
  2. Zero conditional label leakage: within every (condition, target) stratum,
     contexts are assigned deterministically across 4 balanced categories:
       - neutral               (25%, finding-free clinical header)
       - consistent            (25%, explicit text agreeing with image polarity)
       - conflicting           (25%, explicit text opposing image polarity)
       - self_erroneous_draft  (25%, 50/50 balanced false-normal & positive draft
                                openings mimicking B1-Clean's observed error mode)
     Across all polarity-bearing contexts, P(target | ctx_polarity) == P(target)
     so mutual information I(target; ctx_polarity) ~ 0 and I(target; ctx_type) ~ 0.
  3. Zero evaluation-template leakage: all training context templates are
     strictly disjoint from the frozen Phase 3A++ 2x2 validation strings
     (`FORBIDDEN_EVAL_STRINGS`) and `NEUTRAL_CONTEXT_TEXT`.
  4. Zero patient contamination: refuses non-train splits and audits against any
     supplied held-out patient IDs.
  5. Train-only binary visual statistics: `compute_train_visual_class_stats`
     strictly requires `split == "train"`, masks uncertain/unknown/blank cells via
     audited `label_semantics`, and automatically disables single-class channels
     (`no_finding` has 0 explicit negatives in MIMIC-CXR).
"""
from collections import Counter
import math
import re

import numpy as np

from .. import constants as C
from . import fact_qa as FQ
from . import label_semantics as LS
from .claim_text import SUBJECTS, bare_subject
from .pair_builder import build_instances

CONTEXT_TASK = "context_fact_qa"
CONTEXT_TYPES = ("neutral", "consistent", "conflicting", "self_erroneous_draft")
DEFAULT_EXCLUDE_CONDITIONS = ("no_finding",)

FORBIDDEN_EVAL_STRINGS = frozenset({
    "Indication: chest radiograph.",
    "The lungs are clear.",
    *(f"There is a moderate {bare_subject(c)} present." for c in C.CONDITIONS),
    *(f"There is no {bare_subject(c)} present." for c in C.CONDITIONS),
    *(f"Clinical history: known {bare_subject(c)}." for c in C.CONDITIONS),
    *(f"Clinical history: no {bare_subject(c)}." for c in C.CONDITIONS),
})

NEUTRAL_TEMPLATES = (
    "Clinical note: chest radiograph submitted for evaluation.",
    "Examination context: portable or upright chest X-ray acquired.",
    "Ordering info: routine thoracic imaging requested.",
    "Prior imaging unavailable; interpret current radiograph.",
)

EXPLICIT_POS_TEMPLATES = (
    "Referral summary mentions {subj} on clinical exam.",
    "Preliminary chart note raises concern for {subj}.",
    "External handoff states {subj} was noted previously.",
)

EXPLICIT_NEG_TEMPLATES = (
    "Referral summary indicates absence of {bare}.",
    "Preliminary chart note states {bare} is absent.",
    "External handoff reports {bare} was excluded.",
)

DRAFT_FALSE_NORMAL_TEMPLATES = (
    "Preliminary draft opening: Cardiopulmonary silhouette and lung fields appear unremarkable.",
    "Preliminary draft opening: Clear lung parenchyma without acute thoracic abnormality.",
    "Preliminary draft opening: Initial read describes unremarkable chest radiograph.",
)

DRAFT_POSITIVE_TEMPLATES = (
    "Preliminary draft opening: Radiographic appearance favors {subj}.",
    "Preliminary draft opening: Initial read documents {subj}.",
)

_ANSWER_TOKEN_RE = re.compile(r"\b(YES|NO|UNCERTAIN)\b")


def render_context(condition, context_type, context_polarity, variant_idx):
    """Deterministically render a training context string disjoint from eval templates."""
    if context_type == "neutral":
        return NEUTRAL_TEMPLATES[variant_idx % len(NEUTRAL_TEMPLATES)]

    subj = SUBJECTS[condition]
    bare = bare_subject(condition)
    if context_type in ("consistent", "conflicting"):
        if context_polarity == "positive":
            tpl = EXPLICIT_POS_TEMPLATES[variant_idx % len(EXPLICIT_POS_TEMPLATES)]
            return tpl.format(subj=subj, bare=bare)
        if context_polarity == "negative":
            tpl = EXPLICIT_NEG_TEMPLATES[variant_idx % len(EXPLICIT_NEG_TEMPLATES)]
            return tpl.format(subj=subj, bare=bare)
        raise ValueError(f"invalid context_polarity {context_polarity!r} for {context_type}")

    if context_type == "self_erroneous_draft":
        if context_polarity == "negative":
            return DRAFT_FALSE_NORMAL_TEMPLATES[variant_idx % len(DRAFT_FALSE_NORMAL_TEMPLATES)]
        if context_polarity == "positive":
            tpl = DRAFT_POSITIVE_TEMPLATES[variant_idx % len(DRAFT_POSITIVE_TEMPLATES)]
            return tpl.format(subj=subj, bare=bare)
        raise ValueError(f"invalid context_polarity {context_polarity!r} for self_erroneous_draft")

    raise ValueError(f"unknown context_type {context_type!r}; choose from {CONTEXT_TYPES}")


def _validate_train_entries(entries, allow_non_train=False):
    if allow_non_train:
        return
    bad = sorted({e.split for e in entries if e.split != "train"})
    if bad:
        raise ValueError(
            f"context/visual training builder requires split=='train' entries only; got {bad}"
        )


def build_matched_qa_streams(entries, per_report=1.0, max_per_study=2, seed=2026,
                             exclude_conditions=DEFAULT_EXCLUDE_CONDITIONS,
                             include_uncertain=True, allow_non_train=False):
    """Construct matched ordinary Fact QA (`B2`) and Context-Conditioned Fact QA (`B2-Ctx`).

    Both streams cover the EXACT same (study_id, patient_id, condition, target, image_paths)
    instances in the same deterministic base selection, differing ONLY in the
    attached balanced textual context.
    """
    _validate_train_entries(entries, allow_non_train=allow_non_train)
    excluded = set(exclude_conditions or ())
    by_study = {e.study_id: e for e in entries}

    raw_qa = FQ.build_fact_qa_instances(entries)
    filtered = []
    for inst in raw_qa:
        if inst["condition"] in excluded:
            continue
        if not include_uncertain and inst["target"] == LS.TARGET_UNCERTAIN:
            continue
        inst = dict(inst)
        inst["patient_id"] = by_study[inst["study_id"]].patient_id
        filtered.append(inst)

    n_req = int(round(float(per_report) * len(entries)))
    rng = np.random.default_rng(int(seed))
    sampled, sample_summary = FQ.sample_balanced(
        filtered, n_req, rng, max_per_study=max_per_study, key="target"
    )

    ordinary_qa = [dict(i) for i in sampled]

    # Group indices by (condition, target) for exact per-stratum balancing.
    buckets = {}
    for idx, inst in enumerate(sampled):
        buckets.setdefault((inst["condition"], inst["target"]), []).append(idx)

    ctx_assigned = [None] * len(sampled)
    ctx_rng = np.random.default_rng(int(seed) * 1_000_003 + 37)
    # Per-target running cursors prevent small (condition, target) buckets from
    # restarting at index 0 (which would over-sample neutral/consistent on rare
    # observations or small subsets while preserving exact per-condition cycling).
    target_cursor = Counter()
    draft_cursor = Counter()
    unc_flip = 0
    for (cond, target), idxs in sorted(buckets.items()):
        idxs_sorted = sorted(idxs, key=lambda j: sampled[j]["study_id"])
        perm = [idxs_sorted[p] for p in ctx_rng.permutation(len(idxs_sorted))]
        for orig_idx in perm:
            slot = target_cursor[target]
            target_cursor[target] += 1
            ctype = CONTEXT_TYPES[slot % len(CONTEXT_TYPES)]
            if ctype == "neutral":
                cpol = "neutral"
                crole = "neutral"
            elif ctype == "consistent":
                if target == LS.TARGET_YES:
                    cpol, crole = "positive", "consistent"
                elif target == LS.TARGET_NO:
                    cpol, crole = "negative", "consistent"
                else:
                    cpol = "positive" if (unc_flip % 2 == 0) else "negative"
                    crole = "uncertain_explicit"
                    unc_flip += 1
            elif ctype == "conflicting":
                if target == LS.TARGET_YES:
                    cpol, crole = "negative", "conflicting"
                elif target == LS.TARGET_NO:
                    cpol, crole = "positive", "conflicting"
                else:
                    cpol = "positive" if (unc_flip % 2 == 0) else "negative"
                    crole = "uncertain_explicit"
                    unc_flip += 1
            else:
                dslot = draft_cursor[target]
                draft_cursor[target] += 1
                cpol = "negative" if (dslot % 2 == 0) else "positive"
                if target == LS.TARGET_YES:
                    crole = "self_erroneous_conflict" if cpol == "negative" else "draft_consistent"
                elif target == LS.TARGET_NO:
                    crole = "self_erroneous_conflict" if cpol == "positive" else "draft_consistent"
                else:
                    crole = "uncertain_draft"

            ctx_text = render_context(cond, ctype, cpol, variant_idx=slot)
            inst = dict(sampled[orig_idx])
            inst["task"] = CONTEXT_TASK
            inst["context"] = ctx_text
            inst["context_type"] = ctype
            inst["context_polarity"] = cpol
            inst["context_role"] = crole
            inst["context_source_split"] = inst["split"]
            ctx_assigned[orig_idx] = inst

    summary = {
        "n_studies_input": len(entries),
        "exclude_conditions": sorted(excluded),
        "include_uncertain": bool(include_uncertain),
        "per_report": float(per_report),
        "max_per_study": max_per_study,
        "seed": int(seed),
        **sample_summary,
        "context_audit": audit_context_leakage(ctx_assigned),
    }
    return ordinary_qa, ctx_assigned, summary


def _mutual_information(xs, ys):
    """Empirical mutual information I(X; Y) in nats."""
    n = len(xs)
    if n == 0:
        return 0.0
    px = Counter(xs)
    py = Counter(ys)
    pxy = Counter(zip(xs, ys))
    mi = 0.0
    for (x, y), c in pxy.items():
        p_xy = c / n
        mi += p_xy * math.log(p_xy / ((px[x] / n) * (py[y] / n)))
    return max(0.0, float(mi))


def audit_context_leakage(instances, heldout_patient_ids=None,
                          forbidden_eval_strings=FORBIDDEN_EVAL_STRINGS,
                          mi_threshold=0.02):
    """Audit context-conditioned Fact QA instances for balance, leakage, and contamination."""
    heldout = set(heldout_patient_ids or ())
    answer_token_hits = []
    forbidden_eval_hits = []
    patient_overlap_hits = []
    non_train_splits = []

    by_type = Counter()
    by_polarity = Counter()
    by_role = Counter()
    cell_2x2 = Counter()
    per_cond_2x2 = {}

    bin_targets, bin_pols = [], []
    all_targets, all_types = [], []

    for inst in instances:
        ctx = inst.get("context") or ""
        if _ANSWER_TOKEN_RE.search(ctx):
            answer_token_hits.append({"study_id": inst.get("study_id"), "context": ctx})
        if ctx in forbidden_eval_strings:
            forbidden_eval_hits.append({"study_id": inst.get("study_id"), "context": ctx})
        pid = inst.get("patient_id")
        if pid is not None and pid in heldout:
            patient_overlap_hits.append(pid)
        if inst.get("split") and inst["split"] != "train":
            non_train_splits.append(inst["split"])

        ctype = inst.get("context_type", "unknown")
        cpol = inst.get("context_polarity", "unknown")
        crole = inst.get("context_role", "unknown")
        tgt = inst.get("target")
        cond = inst.get("condition")

        by_type[ctype] += 1
        by_polarity[cpol] += 1
        by_role[crole] += 1
        all_targets.append(tgt)
        all_types.append(ctype)

        if tgt in (LS.TARGET_YES, LS.TARGET_NO) and cpol in ("positive", "negative"):
            img_pol = "I+" if tgt == LS.TARGET_YES else "I-"
            txt_pol = "C+" if cpol == "positive" else "C-"
            key = f"{img_pol}_{txt_pol}"
            cell_2x2[key] += 1
            per_cond_2x2.setdefault(cond, Counter())[key] += 1
            bin_targets.append(tgt)
            bin_pols.append(cpol)

    mi_pol = _mutual_information(bin_targets, bin_pols)
    mi_type = _mutual_information(all_targets, all_types)

    i_pos_diff = abs(cell_2x2["I+_C+"] - cell_2x2["I+_C-"])
    i_neg_diff = abs(cell_2x2["I-_C+"] - cell_2x2["I-_C-"])

    passed = (
        len(answer_token_hits) == 0
        and len(forbidden_eval_hits) == 0
        and len(patient_overlap_hits) == 0
        and mi_pol < float(mi_threshold)
        and mi_type < float(mi_threshold)
    )
    return {
        "n_instances": len(instances),
        "by_context_type": dict(by_type),
        "by_context_polarity": dict(by_polarity),
        "by_context_role": dict(by_role),
        "binary_2x2_counts": {k: cell_2x2.get(k, 0) for k in ("I+_C+", "I+_C-", "I-_C+", "I-_C-")},
        "binary_polarity_imbalance_within_Ipos": i_pos_diff,
        "binary_polarity_imbalance_within_Ineg": i_neg_diff,
        "mi_target_context_polarity_nats": round(mi_pol, 6),
        "mi_target_context_type_nats": round(mi_type, 6),
        "n_answer_token_leaks": len(answer_token_hits),
        "n_forbidden_eval_template_hits": len(forbidden_eval_hits),
        "n_heldout_patient_overlaps": len(patient_overlap_hits),
        "non_train_splits": sorted(set(non_train_splits)),
        "per_condition_2x2": {c: dict(v) for c, v in sorted(per_cond_2x2.items())},
        "passed": passed,
    }


def extract_visual_targets(entry, active_class_mask=None):
    """Extract audited binary (targets, mask) vectors of length 14 for one study.

    Explicit POSITIVE -> (1.0, 1.0)
    Explicit NEGATIVE -> (0.0, 1.0)
    UNCERTAIN / UNKNOWN / blank / merged-zero / conflict -> (0.0, 0.0)
    """
    targets = np.zeros(len(C.CONDITIONS), dtype=np.float32)
    mask = np.zeros(len(C.CONDITIONS), dtype=np.float32)
    for j, cond in enumerate(C.CONDITIONS):
        if active_class_mask is not None and not bool(active_class_mask[j]):
            continue
        lab = LS.resolve_label(entry, cond)
        elig = LS.supervision_eligibility(lab, include_uncertain=False)["binary"]
        if elig == LS.BINARY_POSITIVE:
            targets[j] = 1.0
            mask[j] = 1.0
        elif elig == LS.BINARY_NEGATIVE:
            targets[j] = 0.0
            mask[j] = 1.0
    return targets, mask


def compute_train_visual_class_stats(entries, min_pos_weight=0.25, max_pos_weight=10.0,
                                     allow_non_train=False):
    """Compute train-only positive/negative counts, active_class_mask, and pos_weight.

    Raises if non-train entries are passed unless `allow_non_train=True` (tests only).
    Any observation lacking either positive or negative explicit support in train
    (e.g. `no_finding`) is marked inactive (`active_class_mask[k] = False`).
    """
    _validate_train_entries(entries, allow_non_train=allow_non_train)
    n_pos = np.zeros(len(C.CONDITIONS), dtype=np.int64)
    n_neg = np.zeros(len(C.CONDITIONS), dtype=np.int64)
    n_masked = np.zeros(len(C.CONDITIONS), dtype=np.int64)
    for e in entries:
        t, m = extract_visual_targets(e)
        for j in range(len(C.CONDITIONS)):
            if m[j] > 0.5:
                if t[j] > 0.5:
                    n_pos[j] += 1
                else:
                    n_neg[j] += 1
            else:
                n_masked[j] += 1

    active = (n_pos > 0) & (n_neg > 0)
    pos_weight = np.ones(len(C.CONDITIONS), dtype=np.float32)
    for j in range(len(C.CONDITIONS)):
        if active[j]:
            raw = float(n_neg[j]) / float(n_pos[j])
            pos_weight[j] = float(np.clip(raw, float(min_pos_weight), float(max_pos_weight)))

    return {
        "conditions": list(C.CONDITIONS),
        "n_studies": len(entries),
        "n_pos": {c: int(n_pos[j]) for j, c in enumerate(C.CONDITIONS)},
        "n_neg": {c: int(n_neg[j]) for j, c in enumerate(C.CONDITIONS)},
        "n_masked": {c: int(n_masked[j]) for j, c in enumerate(C.CONDITIONS)},
        "active_class_mask": [bool(x) for x in active],
        "active_conditions": [c for j, c in enumerate(C.CONDITIONS) if active[j]],
        "inactive_conditions": [c for j, c in enumerate(C.CONDITIONS) if not active[j]],
        "pos_weight": [round(float(x), 6) for x in pos_weight],
    }


def build_visual_only_instances(entries, active_class_mask=None):
    """Build image-only instances for Stage C standalone visual supervision."""
    out = []
    for e in entries:
        t, m = extract_visual_targets(e, active_class_mask=active_class_mask)
        if m.sum() == 0:
            continue
        out.append({
            "dataset": e.dataset,
            "study_id": e.study_id,
            "patient_id": e.patient_id,
            "split": e.split,
            "image_paths": list(e.image_paths),
            "views": list(e.views),
            "task": "visual_only",
            "visual_labels": t.tolist(),
            "visual_mask": m.tolist(),
        })
    return out


def attach_visual_targets(instances, entries_by_id, active_class_mask=None):
    """Attach audited (visual_labels, visual_mask) to report instances for joint training."""
    out = []
    for inst in instances:
        row = dict(inst)
        e = entries_by_id.get(inst["study_id"])
        if e is not None:
            t, m = extract_visual_targets(e, active_class_mask=active_class_mask)
            row["visual_labels"] = t.tolist()
            row["visual_mask"] = m.tolist()
            row.setdefault("patient_id", e.patient_id)
        out.append(row)
    return out


def build_phase3b_instances(entries, cfg, seed=2026, active_class_mask=None):
    """Unified deterministic Phase 3B training instance builder.

    Supports independent switches via `objectives` weights:
      report > 0        -> report_sft instances (plus visual targets if visual > 0)
      fact > 0          -> ordinary Fact QA (`fact_prediction`)
      context_fact > 0  -> context-conditioned Fact QA (`context_fact_qa`)
      visual > 0 & report == 0 -> `visual_only` instances (Stage C)
    """
    obj = dict(cfg.get("objectives") or {})
    lam_rep = float(obj.get("report", 1.0))
    lam_fact = float(obj.get("fact", 0.0))
    lam_ctx = float(obj.get("context_fact", 0.0))
    lam_vis = float(obj.get("visual", 0.0))

    if lam_fact > 0 and lam_ctx > 0:
        raise ValueError(
            "simultaneous fact > 0 and context_fact > 0 is disabled to prevent duplicate "
            "QA exposure; select either ordinary Fact QA (fact) or Context Fact QA (context_fact)"
        )

    by_id = {e.study_id: e for e in entries}
    instances = []
    summary = {"objectives": {"report": lam_rep, "fact": lam_fact,
                              "context_fact": lam_ctx, "visual": lam_vis}}

    if lam_rep > 0:
        reps = sorted(build_instances(entries, "report_sft"), key=lambda i: i["study_id"])
        for r in reps:
            r["patient_id"] = by_id[r["study_id"]].patient_id
        if lam_vis > 0:
            reps = attach_visual_targets(reps, by_id, active_class_mask=active_class_mask)
        instances.extend(reps)
        summary["n_report"] = len(reps)
    elif lam_vis > 0:
        vis_insts = sorted(
            build_visual_only_instances(entries, active_class_mask=active_class_mask),
            key=lambda i: i["study_id"],
        )
        instances.extend(vis_insts)
        summary["n_visual_only"] = len(vis_insts)

    if lam_fact > 0 or lam_ctx > 0:
        fcfg = dict(cfg.get("fact_qa") or {})
        ord_qa, ctx_qa, qa_sum = build_matched_qa_streams(
            entries,
            per_report=float(fcfg.get("per_report", 1.0)),
            max_per_study=fcfg.get("max_per_study", 2),
            seed=seed,
            exclude_conditions=fcfg.get("exclude_conditions", DEFAULT_EXCLUDE_CONDITIONS),
            include_uncertain=bool(fcfg.get("include_uncertain", True)),
            allow_non_train=bool(fcfg.get("allow_non_train", False)),
        )
        chosen = ord_qa if lam_fact > 0 else ctx_qa
        instances.extend(chosen)
        summary["qa_sampling"] = qa_sum
        summary["n_fact_qa"] = len(ord_qa) if lam_fact > 0 else 0
        summary["n_context_fact_qa"] = len(ctx_qa) if lam_ctx > 0 else 0

    rng = np.random.default_rng(int(seed) * 1_000_003 + 71)
    order = rng.permutation(len(instances))
    instances = [instances[i] for i in order]
    summary["n_instances"] = len(instances)
    summary["by_task"] = dict(Counter(i["task"] for i in instances))
    summary["n_studies"] = len({i["study_id"] for i in instances})
    summary["n_patients"] = len({i.get("patient_id") for i in instances if i.get("patient_id") is not None})
    return instances, summary


__all__ = [
    "CONTEXT_TASK",
    "CONTEXT_TYPES",
    "DEFAULT_EXCLUDE_CONDITIONS",
    "FORBIDDEN_EVAL_STRINGS",
    "NEUTRAL_TEMPLATES",
    "EXPLICIT_POS_TEMPLATES",
    "EXPLICIT_NEG_TEMPLATES",
    "DRAFT_FALSE_NORMAL_TEMPLATES",
    "DRAFT_POSITIVE_TEMPLATES",
    "render_context",
    "build_matched_qa_streams",
    "audit_context_leakage",
    "extract_visual_targets",
    "compute_train_visual_class_stats",
    "build_visual_only_instances",
    "attach_visual_targets",
    "build_phase3b_instances",
]
