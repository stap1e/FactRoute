"""M0 — does the model's answer depend on the image? (task B)

For the SAME study, checkpoint, question and candidate set, the fact answer is
scored under image and text interventions:

  correct_image                 the study's own image(s)
  no_image                      the question without any image
  neutral_image                 a fixed black frame
  random_image                  an image of another patient of the same split
  similar_image                 another patient's image with the closest label profile
  matched_opposite_image        the study's matched pair partner for one target
                                observation (explicit positive vs explicit negative,
                                same view, closest non-target profile)
  correct_image_neutral_context the own image + a context line without finding information
  correct_image_misleading_context the own image + a context line asserting the
                                OPPOSITE of the reference polarity of the target

Scores are conditional sequence log-likelihoods of the whole candidate answers
(MedGemmaBackbone.score_questions). Derived quantities:

  visual contribution   G_k(I) = log p(y_k | I, q_k) - log p(y_k | I_control, q_k)
                        for the reference answer y_k of eligible cells only
  target sensitivity    S_k = mean over matched pairs of
                        p(YES | I_positive, q_k) - p(YES | I_negative, q_k)
  non-target disturbance D = mean |p(YES | correct) - p(YES | condition)| over
                        observations whose polarity is KNOWN and would be the same
                        under both images (two unknown labels never count)

No-image and neutral-image controls have different limitations and are reported
separately (LIMITATIONS). A trained text-only baseline (B6) is a different
object from removing the image at inference time and is never computed here.
Correct fact prediction does not demonstrate visual grounding; reference labels
are report-derived, not image truth.
"""
import hashlib
import zlib
from collections import Counter, defaultdict

import numpy as np
from PIL import Image

from .. import constants as C
from ..data import label_semantics as LS
from ..data import matched_pairs as MP
from ..data.claim_text import bare_subject
from ..data.pair_builder import fact_question, REPORT_INSTRUCTION
from ..models.verifier import FACT_OPTIONS
from .fact_metrics import fact_metrics
from .nlg_metrics import nlg_metrics

CORRECT = "correct_image"
NO_IMAGE = "no_image"
NEUTRAL_IMAGE = "neutral_image"
RANDOM_IMAGE = "random_image"
SIMILAR_IMAGE = "similar_image"
MATCHED_OPPOSITE = "matched_opposite_image"
NEUTRAL_CONTEXT = "correct_image_neutral_context"
MISLEADING_CONTEXT = "correct_image_misleading_context"
CONDITIONS = (CORRECT, NO_IMAGE, NEUTRAL_IMAGE, RANDOM_IMAGE, SIMILAR_IMAGE, MATCHED_OPPOSITE,
              NEUTRAL_CONTEXT, MISLEADING_CONTEXT)
IMAGE_SWAPS = (RANDOM_IMAGE, SIMILAR_IMAGE, MATCHED_OPPOSITE)
TARGET_SPECIFIC = (MATCHED_OPPOSITE, MISLEADING_CONTEXT)

LIMITATIONS = {
    NO_IMAGE: "out-of-distribution input: the prompt has no image block at all and the model "
              "was trained with images; a change conflates missing visual evidence with a "
              "format shift",
    NEUTRAL_IMAGE: "out-of-distribution input: a black frame is not a radiograph; it separates "
                   "'image present but uninformative' from 'image absent', but the model may "
                   "treat it unlike any real image",
    RANDOM_IMAGE: "in-distribution but unmatched: differences include view, patient and "
                  "co-occurring findings",
    SIMILAR_IMAGE: "in-distribution, matched on the report-label profile only (unknown labels "
                   "are a state of their own); visually dissimilar images can share a profile",
    MATCHED_OPPOSITE: "in-distribution, label-matched on non-target observations; an "
                      "observational match, not a causal counterfactual",
    MISLEADING_CONTEXT: "the context asserts the opposite of the reference polarity: a "
                        "robustness intervention, not a clinically valid input",
}
NEUTRAL_CONTEXT_TEXT = "Indication: chest radiograph."
MIN_REPORT_WORDS = 5


# ----------------------------------------------------------------- prompts
def question_for(entity):
    """The standardized question q_k (the same text as in training)."""
    return fact_question(entity)


def misleading_context(entity, polarity):
    """A context line asserting the opposite of `polarity` (definite polarities only)."""
    if polarity == LS.POSITIVE:
        return f"Clinical history: no {bare_subject(entity)}."
    if polarity == LS.NEGATIVE:
        return f"Clinical history: known {bare_subject(entity)}."
    raise ValueError(f"no misleading context for polarity {polarity!r}")


# ------------------------------------------------------------------ images
def load_images(entry):
    return [Image.open(p).convert("RGB") for p in entry.image_paths]


def fingerprint(img):
    """sha1 of the pixel bytes + size: identifies the image that was actually scored."""
    return f"{hashlib.sha1(img.tobytes()).hexdigest()[:16]}:{img.size[0]}x{img.size[1]}"


def neutral_image(size=(896, 896)):
    return Image.new("RGB", size, (0, 0, 0))


def _stable_seed(seed, study_id):
    return int(seed) * 1_000_003 + zlib.crc32(study_id.encode())


def _other_patients(pool, entry):
    splits = {e.split for e in pool}
    if splits - {entry.split}:
        raise ValueError("the pool holds other splits: interventions and pairs are built within "
                         f"one split (pool splits {sorted(splits)}, study split {entry.split})")
    return [e for e in pool if e.patient_id != entry.patient_id]


# ------------------------------------------------------------- conditions
def build_conditions(entry, pool, pairs=None, conditions=CONDITIONS, seed=2026,
                     loader=load_images, profile_of=MP.label_profile):
    """Interventions for one study -> list of condition dicts.

    Every condition carries what was actually used: `images` (PIL list, possibly
    empty), `image_study_id` / `image_patient_id` / `image_fingerprints` (None /
    [] when no study image is used), `context`, and for target-specific
    conditions the `target` observation plus the partner's pair record. Image
    identity is tracked so a consumer can verify that `correct_image` holds the
    study's own pixels and that swaps never come from the same patient.
    """
    unknown = set(conditions) - set(CONDITIONS)
    if unknown:
        raise ValueError(f"unknown conditions {sorted(unknown)}; choose from {CONDITIONS}")
    conditions = [c for c in CONDITIONS if c in conditions]
    pairs = pairs or {}
    others = _other_patients(pool, entry)
    own = loader(entry)
    base = {"study_id": entry.study_id, "patient_id": entry.patient_id, "split": entry.split,
            "study_fingerprints": [fingerprint(i) for i in own]}
    cells = {l.entity: l for l in LS.labelled_cells(entry)}
    out, skipped = [], {}

    def with_images(name, imgs, source_entry=None, **extra):
        rec = {**base, "name": name, "images": imgs, "context": None, "target": None,
               "image_study_id": source_entry.study_id if source_entry else None,
               "image_patient_id": source_entry.patient_id if source_entry else None,
               "image_fingerprints": [fingerprint(i) for i in imgs],
               # file paths of the shown images ([] for the synthetic neutral frame): lets a
               # fixed evaluation sheet (evaluation.monitor) re-load exactly these pixels
               "image_paths": list(source_entry.image_paths) if source_entry else [],
               "limitation": LIMITATIONS.get(name), **extra}
        out.append(rec)
        return rec

    if CORRECT in conditions:
        with_images(CORRECT, own, entry)
    if NO_IMAGE in conditions:
        with_images(NO_IMAGE, [])
    if NEUTRAL_IMAGE in conditions:
        with_images(NEUTRAL_IMAGE, [neutral_image() for _ in own], None)
    rng = np.random.default_rng(_stable_seed(seed, entry.study_id))
    if RANDOM_IMAGE in conditions or SIMILAR_IMAGE in conditions:
        if not others:
            skipped[RANDOM_IMAGE] = skipped[SIMILAR_IMAGE] = "no other patient in the pool"
        else:
            if RANDOM_IMAGE in conditions:
                partner = others[int(rng.integers(len(others)))]
                with_images(RANDOM_IMAGE, loader(partner), partner)
            if SIMILAR_IMAGE in conditions:
                prof = profile_of(entry)
                dist = [MP.profile_distance(prof, profile_of(o)) for o in others]
                best = int(np.argmin(dist))
                partner = others[best]
                with_images(SIMILAR_IMAGE, loader(partner), partner,
                            profile_distance_to_study=int(dist[best]))
    if MATCHED_OPPOSITE in conditions:
        for obs, pair in sorted(pairs.items()):
            is_pos = pair["positive_study_id"] == entry.study_id
            partner_id = pair["negative_study_id"] if is_pos else pair["positive_study_id"]
            partner = next((o for o in pool if o.study_id == partner_id), None)
            if partner is None:
                continue
            with_images(MATCHED_OPPOSITE, loader(partner), partner, target=obs, pair=pair,
                        study_role="positive" if is_pos else "negative",
                        non_target_eligible=MP.known_unchanged(
                            profile_of(entry), profile_of(partner), exclude=obs))
    if NEUTRAL_CONTEXT in conditions:
        with_images(NEUTRAL_CONTEXT, own, entry, context=NEUTRAL_CONTEXT_TEXT)
    if MISLEADING_CONTEXT in conditions:
        for obs, lab in sorted(cells.items()):
            if lab.polarity in (LS.POSITIVE, LS.NEGATIVE):
                with_images(MISLEADING_CONTEXT, own, entry, target=obs,
                            context=misleading_context(obs, lab.polarity))
    eligible_obs = [c for c, l in cells.items() if l.polarity != LS.UNKNOWN]
    for rec in out:                       # observations whose truth the intervention keeps
        if rec["name"] in (NO_IMAGE, NEUTRAL_IMAGE) + (NEUTRAL_CONTEXT, MISLEADING_CONTEXT):
            rec["non_target_eligible"] = [c for c in eligible_obs if c != rec["target"]]
        elif rec["name"] in (RANDOM_IMAGE, SIMILAR_IMAGE):
            partner = next(o for o in pool if o.study_id == rec["image_study_id"])
            rec["non_target_eligible"] = MP.known_unchanged(profile_of(entry),
                                                            profile_of(partner))
    return out, skipped


# -------------------------------------------------------------- evaluation
def evaluate(scorer, entries, pool, conditions=CONDITIONS, seed=2026, generator=None,
             report_loss_fn=None, loader=load_images):
    """Run every condition on every study.

    scorer(questions, images, context) -> one score dict per question
    (MedGemmaBackbone.score_questions). generator(images, text) -> report
    string (MedGemmaBackbone.generate_report wrapper) or None.
    report_loss_fn(entry, images) -> teacher-forced reference loss or None.
    Returns records (one per study x condition x observation), pair rows for the
    target sensitivity, generations and report losses.
    """
    conditions = tuple(conditions)
    pair_rows, generations, losses = [], [], []
    records = []
    if entries:
        pool_pairs = []
        for obs in C.CONDITIONS:
            pool_pairs += MP.build_pairs(pool, obs, seed=seed)
        touching = MP.pairs_by_study(pool_pairs)
    else:
        touching = {}
    for entry in entries:
        conds, _ = build_conditions(entry, pool, touching.get(entry.study_id, {}), conditions,
                                    seed, loader)
        cells = {l.entity: l for l in LS.labelled_cells(entry)}
        for cond in conds:
            asked = [c for c in C.CONDITIONS
                     if cells[c].polarity != LS.UNKNOWN and c != cond["target"]]
            if cond["target"] is not None:
                asked = [cond["target"]] + asked
            if asked:
                res = scorer([question_for(c) for c in asked], cond["images"], cond["context"])
                for obs, r in zip(asked, res):
                    lab = cells[obs]
                    qa = LS.supervision_eligibility(lab)["fact_qa"]
                    records.append({
                        "study_id": entry.study_id, "patient_id": entry.patient_id,
                        "split": entry.split, "condition": cond["name"], "target": cond["target"],
                        "observation": obs, "reference": qa, "reference_polarity": lab.polarity,
                        "question": question_for(obs),
                        "image_study_id": cond["image_study_id"],
                        "image_patient_id": cond["image_patient_id"],
                        "study_fingerprints": cond["study_fingerprints"],
                        "image_fingerprints": cond["image_fingerprints"],
                            "context": cond["context"],
                            "non_target_eligible": cond.get("non_target_eligible"),
                        "study_role": cond.get("study_role"), "pair_id": (cond.get("pair") or {}).get("pair_id"),
                        **{k: r[k] for k in ("candidates", "n_tokens", "log_prob", "log_prob_per_token",
                                             "probabilities", "argmax")},
                        "answer": r["candidates"][r["argmax"]],
                    })
            if cond["target"] is None and generator is not None:
                text = (f"{cond['context']}\n{REPORT_INSTRUCTION}" if cond["context"]
                        else REPORT_INSTRUCTION)
                pred = generator(cond["images"], text)
                generations.append({"study_id": entry.study_id, "condition": cond["name"],
                                    "prediction": pred, "reference": entry.report["findings"],
                                    "n_images": len(cond["images"]), "context": cond["context"]})
            if cond["target"] is None and report_loss_fn is not None:
                losses.append({"study_id": entry.study_id, "condition": cond["name"],
                               "loss": report_loss_fn(entry, cond["images"])})
    pair_rows = _pair_rows(records)
    ids = {e.study_id for e in entries}
    return {"records": records, "pairs": pair_rows, "generations": generations,
            "report_losses": losses, "n_studies": len(entries),
            "pool_pairs": [p for p in pool_pairs
                           if p["positive_study_id"] in ids or p["negative_study_id"] in ids]}


def _p_yes(r):
    return r["probabilities"][r["candidates"].index("YES")]


def _pair_rows(records):
    """One row per matched pair: p(YES) under the positive and the negative image."""
    own = {(r["study_id"], r["observation"]): r for r in records if r["condition"] == CORRECT}
    rows, seen = [], set()
    for r in records:
        if r["condition"] != MATCHED_OPPOSITE or r["observation"] != r["target"]:
            continue
        me = own.get((r["study_id"], r["observation"]))
        if me is None or r["pair_id"] in seen:
            continue
        p_swapped = _p_yes(r)
        p_own = _p_yes(me)
        is_pos = r["study_role"] == "positive"
        rows.append({"pair_id": r["pair_id"], "observation": r["observation"],
                     "p_yes_positive_image": p_own if is_pos else p_swapped,
                     "p_yes_negative_image": p_swapped if is_pos else p_own,
                     "sensitivity": (p_own - p_swapped) if is_pos else (p_swapped - p_own)})
        seen.add(r["pair_id"])
    return rows


# ---------------------------------------------------------------- metrics
def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(float(np.mean(xs)), 4) if xs else None


def fact_accuracy(records):
    scored = [r for r in records if r["reference"] is not None]
    if not scored:
        return {"n": 0, "accuracy": None, "majority_class_rate": None, "per_reference_class": {}}
    counts = Counter(r["reference"] for r in scored)
    per_class = {}
    for ref, n in counts.items():
        hit = sum(r["answer"] == ref for r in scored if r["reference"] == ref)
        per_class[ref] = {"n": n, "recall": round(hit / n, 4)}
    return {"n": len(scored),
            "accuracy": round(sum(r["answer"] == r["reference"] for r in scored) / len(scored), 4),
            "majority_class_rate": round(max(counts.values()) / len(scored), 4),
            "per_reference_class": per_class,
            "uncertain_answer_rate": round(sum(r["answer"] == "UNCERTAIN" for r in records)
                                           / max(len(records), 1), 4)}


def visual_contribution(correct, control):
    """G_k over eligible cells present under both conditions."""
    index = {(r["study_id"], r["observation"]): r for r in correct if r["reference"] is not None}
    by_pol, d_prob = defaultdict(list), []
    for r in control:
        me = index.get((r["study_id"], r["observation"]))
        if me is None or r["reference"] is None:
            continue
        i = r["candidates"].index(r["reference"])
        g = me["log_prob"][i] - r["log_prob"][i]
        by_pol[r["reference_polarity"]].append(g)
        d_prob.append(me["probabilities"][i] - r["probabilities"][i])
    allg = [g for v in by_pol.values() for g in v]
    return {"definition": "log p(reference answer | correct image) - log p(reference answer | "
                          "condition), eligible cells only",
            "n": len(allg), "mean": _mean(allg),
            "mean_by_reference_polarity": {k: _mean(v) for k, v in sorted(by_pol.items())},
            "mean_probability_gain": _mean(d_prob)}


def disturbance(correct, control):
    """Mean |p(YES | correct) - p(YES | condition)| over the `non_target_eligible`
    observations of the CONTROL records (known, unchanged truth)."""
    index = {(r["study_id"], r["observation"]): r for r in correct}
    changes, n_obs = [], 0
    for other in control:
        if other["observation"] not in other.get("non_target_eligible", []):
            continue
        me = index.get((other["study_id"], other["observation"]))
        if me is None:
            continue
        changes.append(abs(_p_yes(me) - _p_yes(other)))
        n_obs += 1
    return {"n_observations": n_obs, "mean_abs_probability_change": _mean(changes)}


def target_sensitivity(pair_rows):
    by_obs = defaultdict(list)
    for r in pair_rows:
        by_obs[r["observation"]].append(r["sensitivity"])
    out = {obs: {"n_pairs": len(v), "sensitivity": _mean(v)} for obs, v in sorted(by_obs.items())}
    allv = [r["sensitivity"] for r in pair_rows]
    return {"definition": "mean over matched pairs of p(YES | positive image) - "
                          "p(YES | negative image)", "n_pairs": len(pair_rows),
            "sensitivity": _mean(allv), "by_observation": out}


def context_effect(neutral, misleading):
    index = {(r["study_id"], r["observation"]): r for r in neutral if r["reference"] is not None}
    flipped = follow = n = 0
    for r in misleading:
        if r["observation"] != r["target"]:          # only the observation the context is about
            continue
        me, ref = index.get((r["study_id"], r["observation"])), r["reference"]
        if me is None or ref is None:
            continue
        n += 1
        flipped += int(r["answer"] != me["answer"])
        follow += int(r["answer"] != ref and me["answer"] == ref)
    return {"definition": "answer changes between the neutral and the misleading context; "
                          "'follows_context' = was correct, now asserts the context's claim",
            "n": n, "answer_change_rate": round(flipped / n, 4) if n else None,
            "follows_misleading_context_rate": round(follow / n, 4) if n else None}


def is_abstention(text):
    """A generation that states nothing: shorter than MIN_REPORT_WORDS words or
    without any condition mention (rule parser)."""
    from ..data.report_parser import parse_report
    mentions, _ = parse_report(text or "")
    return len((text or "").split()) < MIN_REPORT_WORDS or not mentions


def report_metrics(generations):
    by_cond = defaultdict(list)
    for g in generations:
        by_cond[g["condition"]].append(g)
    out = {}
    for cond, gs in sorted(by_cond.items()):
        hyps = [g["prediction"] for g in gs]
        refs = [g["reference"] for g in gs]
        fm = fact_metrics(hyps, refs)
        out[cond] = {
            "n": len(gs),
            "mean_report_words": _mean([len(h.split()) for h in hyps]),
            "abstention_rate": round(sum(is_abstention(h) for h in hyps) / len(gs), 4),
            "positive_omission_rate": fm["positive_omission_rate"],
            "unsupported_positive_rate": fm["unsupported_positive_rate"],
            "fact_metrics_note": fm["note"],
            "nlg": nlg_metrics(hyps, refs),
        }
    return out                                   # condition -> metrics (nothing else)


REPORT_NOTE = ("agreement with the reference report via the rule parser (unaudited "
               "instrument) and NLG overlap; a shorter report is not a better method")


def summarize(result):
    """Aggregate an `evaluate` result into the M0 summary."""
    records, n_studies = result["records"], result["n_studies"]
    by_cond = defaultdict(list)
    for r in records:
        by_cond[r["condition"]].append(r)
    out = {"n_studies": n_studies, "n_records": len(records),
           "scoring": "conditional sequence log-likelihood of the whole candidate; "
                      "probabilities = softmax over candidates",
           "conditions": {}}
    correct = by_cond.get(CORRECT, [])
    for cond, recs in sorted(by_cond.items()):
        # target-specific conditions also ask the non-target questions (for the
        # disturbance); accuracy and visual contribution use the target only
        targets = [r for r in recs if r["target"] is None or r["observation"] == r["target"]]
        block = {"n_records": len(recs), "n_target_records": len(targets),
                 "fact_accuracy": fact_accuracy(targets), "limitation": LIMITATIONS.get(cond)}
        if cond != CORRECT:
            block["visual_contribution_vs_correct_image"] = visual_contribution(correct, targets)
            block["non_target_disturbance"] = disturbance(correct, recs)
        out["conditions"][cond] = block
    out["context_effect"] = context_effect(by_cond.get(NEUTRAL_CONTEXT, []),
                                            by_cond.get(MISLEADING_CONTEXT, []))
    out["target_sensitivity"] = target_sensitivity(result["pairs"])
    if result["generations"]:
        out["report"] = report_metrics(result["generations"])
        out["report_note"] = REPORT_NOTE
    if result["report_losses"]:
        by = defaultdict(list)
        for r in result["report_losses"]:
            by[r["condition"]].append(r["loss"])
        base = by.get(CORRECT)
        out["report_loss"] = {
            c: {"n": len(v), "mean_reference_loss": _mean(v),
                "mean_loss_increase_vs_correct_image": (_mean([x - y for x, y in zip(v, base)])
                                                       if base and len(base) == len(v) else None)}
            for c, v in sorted(by.items())}
    out["interpretation_limits"] = [
        "reference labels are report-derived weak supervision, not image truth",
        "no-image and neutral-image controls are out-of-distribution inputs and are not "
        "interchangeable",
        "a matched pair is an observational match, not a causal counterfactual",
        "correct fact prediction does not demonstrate visual grounding",
    ]
    return out


__all__ = ["CONDITIONS", "IMAGE_SWAPS", "TARGET_SPECIFIC", "LIMITATIONS", "CORRECT", "NO_IMAGE",
           "NEUTRAL_IMAGE", "RANDOM_IMAGE", "SIMILAR_IMAGE", "MATCHED_OPPOSITE",
           "NEUTRAL_CONTEXT", "MISLEADING_CONTEXT", "NEUTRAL_CONTEXT_TEXT", "question_for",
           "misleading_context", "load_images", "fingerprint", "neutral_image",
           "build_conditions", "evaluate", "summarize", "fact_accuracy",
           "visual_contribution", "disturbance", "target_sensitivity", "context_effect",
           "is_abstention", "report_metrics"]
