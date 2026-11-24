"""Fact-level metrics (spec §16.3) with one-to-one matching.

MEASURED THING (must be reported this way): agreement between the GENERATED
report and the REFERENCE report at the fact level — NOT image-level absolute
correctness. Condition mentions are extracted from both texts with the same
rule parser; each condition matches at most once (dedup by entity).

Metrics: condition F1 (mention-level), positive-class F1 (polarity==present),
omission rate (in ref, missing from gen), unsupported rate (in gen, absent
from ref).
"""
from ..data.report_parser import parse_report
from .. import constants as C


def _mention_sets(text):
    mentions, _ = parse_report(text)
    present, allm = set(), set()
    for m in mentions:
        allm.add(m["cond"])
        if m["polarity"] == C.POLARITY_PRESENT:
            present.add(m["cond"])
    return allm, present


def fact_metrics(hypotheses, references):
    omissions = unsupported = ref_total = gen_total = 0
    tp = fp = fn = 0
    tp_pos = fp_pos = fn_pos = 0
    for hyp, ref in zip(hypotheses, references):
        gen_all, gen_pos = _mention_sets(hyp)
        ref_all, ref_pos = _mention_sets(ref)
        ref_total += len(ref_all)
        gen_total += len(gen_all)
        omissions += len(ref_all - gen_all)
        unsupported += len(gen_all - ref_all)
        tp += len(gen_all & ref_all); fp += len(gen_all - ref_all); fn += len(ref_all - gen_all)
        tp_pos += len(gen_pos & ref_pos); fp_pos += len(gen_pos - ref_pos)
        fn_pos += len(ref_pos - gen_pos)
    f1 = lambda tp, fp, fn: (round(2 * tp / (2 * tp + fp + fn), 4)  # noqa: E731
                             if 2 * tp + fp + fn else 0.0)
    return {
        "condition_f1": f1(tp, fp, fn),
        "positive_f1": f1(tp_pos, fp_pos, fn_pos),
        "omission_rate": round(omissions / ref_total, 4) if ref_total else 0.0,
        "unsupported_fact_rate": round(unsupported / gen_total, 4) if gen_total else 0.0,
        "n_reports": len(hypotheses),
        "note": "report-reference agreement, NOT image-level correctness "
                "(spec §16.3 requirement)",
    }
