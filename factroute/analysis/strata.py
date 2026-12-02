"""Generalization experiment strata (task document §16).

Every stratum is DEFINED from TRAIN statistics only; evaluation studies are
then labelled with those train definitions. Which combinations are "rare" is a
property of the training distribution, never of any evaluation outcome.

Strata
  ordinary                         every study of the evaluation split
  normal / abnormal                normal: `no_finding` positive and no other
                                   positive observation; abnormal: any other positive
  rare_combination                 the study HAS a positive finding and its set of
                                   positive observations is rare in train (frequency
                                   <= `rare_max_frequency`) or never seen in train;
                                   a study without any positive finding is not rare
  matched_disease_discordant       count of positive-negative pairs that
                                   data.matched_pairs can build in the split (the
                                   pairs themselves come from that module)
  conflicting_visual_textual       not a study subset: it is produced at
                                   evaluation time (M0 misleading context)
  iu_frontal_only                  BLOCKED on this source: the manifest's view
                                   field is one row-level value copied onto both
                                   images, so frontal images cannot be selected
  independent_visual_evaluation    from evaluation.independent_labels.availability
                                   (UNAVAILABLE on this host)

Each stratum records its confounders: projection distribution, disease
prevalence, number of images per study, number of studies / patients.
"""
from collections import Counter

from ..data import label_semantics as LS


def positive_set(entry):
    """The set of observations with a positive label (no_finding kept apart)."""
    return frozenset(l.entity for l in LS.labelled_cells(entry)
                     if l.polarity == LS.POSITIVE and l.entity != "no_finding")


def combination_frequency(train_entries):
    """{positive combination: share of train studies with exactly that set}."""
    n = len(train_entries) or 1
    return {k: v / n for k, v in Counter(positive_set(e) for e in train_entries).items()}


def rare_combinations(train_entries, rare_max_frequency=0.01):
    """Combinations that occur in at most `rare_max_frequency` of train studies."""
    return {k for k, f in combination_frequency(train_entries).items() if f <= rare_max_frequency}


def _confounders(entries):
    views = Counter(v for e in entries for v in e.views)
    prev = Counter(o for e in entries for o in positive_set(e))
    return {"n_studies": len(entries), "n_patients": len({e.patient_id for e in entries}),
            "projection": dict(views), "images_per_study": round(
                sum(len(e.image_paths) for e in entries) / max(len(entries), 1), 3),
            "positive_prevalence": {o: round(n / max(len(entries), 1), 4) for o, n in sorted(prev.items())}}


def is_normal(entry):
    cells = {l.entity: l for l in LS.labelled_cells(entry)}
    return (cells["no_finding"].polarity == LS.POSITIVE
            and not any(l.polarity == LS.POSITIVE for o, l in cells.items() if o != "no_finding"))


def build_strata(train_entries, eval_entries, dataset="mimic_cxr", rare_max_frequency=0.01,
                 independent_availability=None):
    """Stratum manifest of one evaluation split under the TRAIN definitions."""
    if not train_entries:
        raise ValueError("strata need the training entries: definitions come from train only")
    if len({e.split for e in eval_entries}) > 1:
        raise ValueError("pass the entries of ONE evaluation split")
    rare = rare_combinations(train_entries, rare_max_frequency)
    seen = set(positive_set(e) for e in train_entries)
    ids = {"ordinary": [e.study_id for e in eval_entries],
           "normal": [e.study_id for e in eval_entries if is_normal(e)],
           "abnormal": [e.study_id for e in eval_entries if not is_normal(e)],
           # a study WITH a positive finding whose combination is rare in train or unseen
           "rare_combination": [e.study_id for e in eval_entries if positive_set(e)
                                and (positive_set(e) in rare or positive_set(e) not in seen)]}
    by_id = {e.study_id: e for e in eval_entries}
    out = {"dataset": dataset, "split": eval_entries[0].split if eval_entries else None,
           "definitions_from": "train only", "rare_max_frequency": rare_max_frequency,
           "n_rare_combinations_in_train": len(rare), "strata": {}}
    for name, study_ids in ids.items():
        members = [by_id[s] for s in study_ids]
        out["strata"][name] = {"n_studies": len(study_ids), "study_ids": study_ids,
                               "confounders": _confounders(members)}
    out["strata"]["conflicting_visual_textual"] = {
        "status": "EVALUATION_TIME", "note": "produced by the M0 misleading-context condition; "
                                              "not a study subset"}
    out["strata"]["iu_frontal_only"] = {
        "status": "BLOCKED" if dataset == "iu_xray" else "NOT_APPLICABLE",
        "note": "the IU manifest carries one row-level view value copied onto both images; "
                "frontal images cannot be selected without per-image metadata"}
    out["strata"]["independent_visual_evaluation"] = independent_availability or {
        "status": "UNAVAILABLE",
        "note": "no independent image-level annotation is declared (evaluation.independent_labels)"}
    return out


__all__ = ["positive_set", "combination_frequency", "rare_combinations", "is_normal", "build_strata"]
