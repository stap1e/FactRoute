"""Hallucination taxonomy (task H): categories reported SEPARATELY, and only
those the instrument can measure.

Instrument limits are explicit: findings in a report are read with the rule
parser (unaudited) and compared with report-derived reference labels. So the
measurable categories are:

  false_positive_finding            asserted present, reference says explicitly absent
  incorrect_negated_finding         asserted absent, reference says present
  unsupported_historical_comparison a generated sentence about change / comparison:
                                    the model's input holds no prior image
  unsupported_clinical_history_claim a generated sentence about history: the input
                                    holds no clinical context
  clinically_relevant_omission      present in the reference, not asserted

Categories that need annotations no source here has are NOT reported (listed
under `not_measurable` with the reason): anatomical location, laterality,
severity / attributes, diagnostic certainty. Statements about observations whose
reference label is unknown are counted as `unverifiable`, never as correct or
wrong. Every count travels with the number of generated statements, because a
model that says less hallucinates less by construction.
"""
from .. import constants as C
from ..data import label_semantics as LS
from ..data import evidence_annotation as EA
from ..data.report_parser import split_sentences, extract_condition_mentions

MEASURABLE = ("false_positive_finding", "incorrect_negated_finding",
              "unsupported_historical_comparison", "unsupported_clinical_history_claim",
              "clinically_relevant_omission")
NOT_MEASURABLE = {
    "incorrect_anatomical_location": "no location annotation in any source here",
    "incorrect_laterality": "no laterality annotation in any source here",
    "incorrect_severity_or_attribute": "no severity / attribute annotation in any source here",
    "unsupported_diagnostic_certainty": "no certainty annotation in any source here",
}


def _rate(num, den):
    return round(num / den, 4) if den else None


def hallucination_taxonomy(hyp, entry):
    """Counts, examples and per-statement rates of ONE generated report."""
    cells = {l.entity: l for l in LS.labelled_cells(entry)}
    counts = {k: 0 for k in MEASURABLE}
    examples = {k: [] for k in MEASURABLE}
    asserted, unverifiable = {}, 0
    for sent in split_sentences(hyp or ""):
        req = EA.required_evidence(sent, None)
        if req == C.REQUIRED_EVIDENCE_PRIOR_IMAGE:
            counts["unsupported_historical_comparison"] += 1
            examples["unsupported_historical_comparison"].append(sent)
        elif req == C.REQUIRED_EVIDENCE_CLINICAL_CONTEXT:
            counts["unsupported_clinical_history_claim"] += 1
            examples["unsupported_clinical_history_claim"].append(sent)
        for m in extract_condition_mentions(sent):
            lab = cells[m["cond"]]
            if lab.polarity == LS.UNKNOWN:
                unverifiable += 1                     # cannot be scored either way
                continue
            if m["polarity"] == C.POLARITY_PRESENT:
                asserted[m["cond"]] = True
                if lab.polarity == LS.NEGATIVE:
                    counts["false_positive_finding"] += 1
                    examples["false_positive_finding"].append(sent)
            elif m["polarity"] == C.POLARITY_ABSENT and lab.polarity == LS.POSITIVE:
                counts["incorrect_negated_finding"] += 1
                examples["incorrect_negated_finding"].append(sent)
    for obs, lab in cells.items():
        if lab.polarity == LS.POSITIVE and obs not in asserted:
            counts["clinically_relevant_omission"] += 1
    n_statements = sum(len(extract_condition_mentions(s)) for s in split_sentences(hyp or ""))
    per_statement = {k: _rate(counts[k], n_statements) for k in MEASURABLE if k != "clinically_relevant_omission"}
    return {"n_generated_statements": n_statements, "n_unverifiable_statements": unverifiable,
            "counts": counts, "per_generated_statement": per_statement,
            "examples": examples, "not_measurable": NOT_MEASURABLE,
            "note": "rule-parsed statements against report-derived labels; not image truth"}


def aggregate(taxonomies):
    """Sum over reports -> totals and rates with the statement count kept."""
    if not taxonomies:
        return {"n_reports": 0}
    tot = {k: sum(t["counts"][k] for t in taxonomies) for k in MEASURABLE}
    n = sum(t["n_generated_statements"] for t in taxonomies)
    return {"n_reports": len(taxonomies), "n_generated_statements": n,
            "n_unverifiable_statements": sum(t["n_unverifiable_statements"] for t in taxonomies),
            "totals": tot,
            "per_report": {k: _rate(v, len(taxonomies)) for k, v in tot.items()},
            "per_generated_statement": {k: _rate(tot[k], n) for k in MEASURABLE
                                        if k != "clinically_relevant_omission"},
            "not_measurable": NOT_MEASURABLE}


__all__ = ["MEASURABLE", "NOT_MEASURABLE", "hallucination_taxonomy", "aggregate"]
