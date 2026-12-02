"""Generative fact verification built from the LABEL SOURCES (B4).

An instance is image(s) + one candidate medical statement -> the answer word
SUPPORTED / CONTRADICTED / INSUFFICIENT (a language-model token target, not a
classification head). Which targets a source can justify:

  label positive or EXPLICIT negative   the statement asserting that polarity
                                        is SUPPORTED, the statement asserting
                                        the opposite is CONTRADICTED
  label uncertain (a hedged report)     both definite statements are
                                        INSUFFICIENT — the reference cannot decide
  statement about CHANGE (prior image)  always INSUFFICIENT: the required
                                        evidence is not in the input, which is not
                                        the same as the statement being false
  label unknown / unmentioned            NO instance: a finding absent from the
                                        reference is never "contradicted" by it

Verdicts are agreement with the reference-report labels (report-derived weak
supervision), never image truth. Every definite cell yields one SUPPORTED and
one CONTRADICTED instance, and the sampler balances the (statement type,
verdict) strata, so the claim text alone does not reveal its verdict
(`text_shortcut_audit` reports the residual ceiling and must travel with any
B4 number). No laterality or severity claims are generated: no source here can
decide them.
"""
from collections import Counter

from .. import constants as C
from . import label_semantics as LS
from .claim_text import render_claim, claim_prompt, historical_body

TASK = "verification"
VERDICT_WORD = {C.VERDICT_SUPPORTED: "SUPPORTED", C.VERDICT_CONTRADICTED: "CONTRADICTED",
                C.VERDICT_INSUFFICIENT: "INSUFFICIENT"}
REASON_HEDGED = "hedged_reference"
REASON_NO_EVIDENCE = "evidence_unavailable:prior_image"
DEFINITE = (C.POLARITY_PRESENT, C.POLARITY_ABSENT)


def label_verification_instances(entries, split=None):
    """Verification instances whose target the label sources justify."""
    out = []
    for e in entries:
        if split is not None and e.split != split:
            continue
        base = {"dataset": e.dataset, "study_id": e.study_id, "split": e.split,
                "image_paths": list(e.image_paths), "views": list(e.views)}
        for l in LS.labelled_cells(e):
            if l.polarity in (LS.POSITIVE, LS.NEGATIVE):
                for claim_polarity in DEFINITE:
                    agrees = (claim_polarity == C.POLARITY_PRESENT) == (l.polarity == LS.POSITIVE)
                    verdict = C.VERDICT_SUPPORTED if agrees else C.VERDICT_CONTRADICTED
                    out.append({**base, "task": TASK, "entity": l.entity,
                                "claim": render_claim(l.entity, claim_polarity),
                                "claim_polarity": claim_polarity,
                                "target": VERDICT_WORD[verdict], "verdict": verdict,
                                "verdict_reason": f"explicit_{l.polarity}",
                                "label_source": l.label_source,
                                "stratum": f"{claim_polarity}|{verdict}"})
                out.append({**base, "task": TASK, "entity": l.entity,
                            "claim": claim_prompt(historical_body(l.entity)),
                            "claim_polarity": "historical_change",
                            "target": VERDICT_WORD[C.VERDICT_INSUFFICIENT],
                            "verdict": C.VERDICT_INSUFFICIENT, "verdict_reason": REASON_NO_EVIDENCE,
                            "label_source": l.label_source,
                            "stratum": "historical_change|insufficient_evidence"})
            elif l.polarity == LS.UNCERTAIN:
                for claim_polarity in DEFINITE:
                    out.append({**base, "task": TASK, "entity": l.entity,
                                "claim": render_claim(l.entity, claim_polarity),
                                "claim_polarity": claim_polarity,
                                "target": VERDICT_WORD[C.VERDICT_INSUFFICIENT],
                                "verdict": C.VERDICT_INSUFFICIENT, "verdict_reason": REASON_HEDGED,
                                "label_source": l.label_source,
                                "stratum": f"{claim_polarity}|insufficient_evidence"})
    return out


def shortcut_audit(instances):
    """What a verifier that reads the claim TEXT but not the image can score.

    Reported separately for the DEFINITE claims ("the X-ray shows ... / there is
    no ..."), which only the image can decide, and for the evidence-unavailable
    claims (change / history statements), whose INSUFFICIENT verdict is
    decidable from the text by design: a text-only rule learns "comparison
    statement -> insufficient" without ever looking at the image. The definite
    ceiling is the number a verifier has to beat to show image use.
    """
    if not instances:
        return {"n_instances": 0, "text_only_accuracy_ceiling": None}
    groups = {"definite": [i for i in instances if i["verdict_reason"].startswith("explicit")],
              "evidence_unavailable": [i for i in instances
                                       if not i["verdict_reason"].startswith("explicit")]}
    out = {"n_instances": len(instances)}
    total = Counter(i["verdict"] for i in instances)
    for name, group in groups.items():
        by_claim = {}
        for inst in group:
            by_claim.setdefault(inst["claim"], Counter())[inst["verdict"]] += 1
        out[f"n_{name}_claims"] = len(group)
        out[f"ceiling_{name}_claims"] = (
            round(sum(max(c.values()) for c in by_claim.values()) / len(group), 4) if group else None)
    hits = ((out["ceiling_definite_claims"] or 0) * len(groups["definite"])
            + (out["ceiling_evidence_unavailable_claims"] or 0) * len(groups["evidence_unavailable"]))
    out["text_only_accuracy_ceiling"] = round(hits / len(instances), 4)
    out["verdict_counts"] = dict(sorted(total.items()))
    out["note"] = ("best a text-only rule can do; a verifier must beat ceiling_definite_claims "
                   "to show image use (the evidence-unavailable claims are text-decidable by design)")
    return out


__all__ = ["TASK", "VERDICT_WORD", "REASON_HEDGED", "REASON_NO_EVIDENCE",
           "label_verification_instances", "shortcut_audit"]
