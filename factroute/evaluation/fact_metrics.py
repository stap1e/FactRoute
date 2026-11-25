"""Fact-level metrics (spec §16.3) with one-to-one matching.

MEASURED THING (must be reported this way): agreement between the GENERATED
report and the REFERENCE report at the fact level — NOT image-level absolute
correctness. Condition mentions are extracted from both texts with the same
rule parser (coarse: P=0.56 / R=0.49 against the stored labeler for positive
mentions — see report_parser); each condition matches at most once per report.

Two families of rates are reported:

  positive_* (recommended)   count only PRESENT mentions:
      positive_omission_rate       findings present in the reference and not
                                    asserted by the generated report
      unsupported_positive_rate    findings asserted by the generated report
                                    and not present in the reference
      contradicted_positive_rate   findings asserted by the generated report
                                    that the reference explicitly NEGATES
  *_any_polarity (v1 keys, kept for continuity) count mentions of ANY polarity,
  including negations: "No pneumothorax." against "Clear lungs." counted as an
  unsupported fact, so a model listing more negatives scored as more
  hallucinatory (review MJ-02). Do not map these to "Hallucination".
"""
from ..data.report_parser import parse_report
from .. import constants as C


def _mention_sets(text):
    mentions, _ = parse_report(text)
    present, negated, allm = set(), set(), set()
    for m in mentions:
        allm.add(m["cond"])
        if m["polarity"] == C.POLARITY_PRESENT:
            present.add(m["cond"])
        elif m["polarity"] == C.POLARITY_ABSENT:
            negated.add(m["cond"])
    return allm, present, negated


def _rate(num, den):
    return round(num / den, 4) if den else 0.0


def fact_metrics(hypotheses, references):
    if len(hypotheses) != len(references):
        raise ValueError("hypotheses and references must be aligned")
    omissions = unsupported = ref_total = gen_total = 0
    tp = fp = fn = 0
    tp_pos = fp_pos = fn_pos = 0
    pos_ref = pos_gen = pos_omitted = pos_unsupported = pos_contradicted = 0
    for hyp, ref in zip(hypotheses, references):
        gen_all, gen_pos, _gen_neg = _mention_sets(hyp)
        ref_all, ref_pos, ref_neg = _mention_sets(ref)
        ref_total += len(ref_all)
        gen_total += len(gen_all)
        omissions += len(ref_all - gen_all)
        unsupported += len(gen_all - ref_all)
        tp += len(gen_all & ref_all)
        fp += len(gen_all - ref_all)
        fn += len(ref_all - gen_all)
        tp_pos += len(gen_pos & ref_pos)
        fp_pos += len(gen_pos - ref_pos)
        fn_pos += len(ref_pos - gen_pos)
        pos_ref += len(ref_pos)
        pos_gen += len(gen_pos)
        pos_omitted += len(ref_pos - gen_pos)
        pos_unsupported += len(gen_pos - ref_pos)
        pos_contradicted += len((gen_pos - ref_pos) & ref_neg)

    def f1(tp_, fp_, fn_):
        return round(2 * tp_ / (2 * tp_ + fp_ + fn_), 4) if 2 * tp_ + fp_ + fn_ else 0.0

    return {
        "condition_f1": f1(tp, fp, fn),
        "positive_f1": f1(tp_pos, fp_pos, fn_pos),
        "positive_omission_rate": _rate(pos_omitted, pos_ref),
        "unsupported_positive_rate": _rate(pos_unsupported, pos_gen),
        "contradicted_positive_rate": _rate(pos_contradicted, pos_gen),
        "n_positive_ref": pos_ref,
        "n_positive_gen": pos_gen,
        # v1 semantics (any polarity, negations included) — kept, not recommended
        "omission_rate_any_polarity": _rate(omissions, ref_total),
        "unsupported_fact_rate_any_polarity": _rate(unsupported, gen_total),
        "omission_rate": _rate(omissions, ref_total),
        "unsupported_fact_rate": _rate(unsupported, gen_total),
        "n_reports": len(hypotheses),
        "note": "report-reference agreement, NOT image-level correctness "
                "(spec §16.3 requirement); omission_rate/unsupported_fact_rate "
                "count mentions of ANY polarity incl. negations — use the "
                "positive_* rates for findings",
    }
