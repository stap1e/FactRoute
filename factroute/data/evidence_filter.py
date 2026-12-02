"""M2 — evidence-aware report supervision (task E).

Arms (identifiers keep the letters of the task document):
  A_raw        the findings text untouched (hard line breaks included)
  A_original   all sentences kept, re-joined with single spaces: the reference
               every removal arm is compared with, so that whitespace
               normalisation is never confounded with filtering
  B            evidence-aware REMOVAL of COMPARISON-ONLY sentences: a change /
               history claim without any observation, whose required evidence the
               model's input does not contain (prior image / clinical context)
  C            budget-matched RANDOM fact removal: as many FACT-BEARING sentences
               as arm B removes, drawn from the seed
  D            prior-comparison-only removal (arm B restricted to prior-image cues)
  E            token-loss masking: the text stays, the removed sentences' tokens
               get weight 0 (arm E remains blocked unless explicitly allowed)

Primary loss (available evidence 1, clearly unavailable 0, unknown 1):
    L_report = - sum_t w_t log p(r_t | I, r_<t) / sum_t w_t

Granularity and what can be removed. A mention asserts something about a
finding on the CURRENT image (present / absent / uncertain): that claim's
evidence is available even when the same sentence adds a comparison ("...are
unchanged", "...has improved") or a history cue. The keyword rules cannot
split the two claims inside a sentence, so a sentence with an unavailable cue
AND an observation is `mixed` and is KEPT — removing it would drop available
clinical facts (a survey of 4,000 train reports showed a whole-sentence rule
dropping 826 present support-device mentions alone). Only `comparison_only`
sentences (a cue, no observation) are removed, and nothing about a finding is
lost with them. The comparison content of mixed sentences cannot be filtered
at this granularity; masking it needs reliable clause spans (arm E, blocked).

The classification rests on the rule parser and the keyword evidence rules,
both UNAUDITED; every transformation carries its provenance so a human can
audit what was removed, and no M2 result may be reported before that audit.
Primary loss (available evidence 1, clearly unavailable 0, unknown 1):
    L_report = - sum_t w_t log p(r_t | I, r_<t) / sum_t w_t

Granularity is the SENTENCE. A sentence that mixes an unavailable comparison
with an available finding is kept (`mixed`): nothing available is ever removed
with it. The classification rests on the rule parser and the keyword evidence
rules, both UNAUDITED (PRESENT mentions P=0.56 / R=0.49 against the label
sources); every transformation therefore carries its provenance so a human can
audit what was removed, and no M2 result may be reported before that audit.
"""
import re
import zlib
from collections import Counter

import numpy as np

from .. import constants as C
from . import evidence_annotation as EA
from .report_parser import split_sentences, extract_condition_mentions, PARSER_VERSION

ARMS = ("A_raw", "A_original", "B", "C", "D", "E")
ARM_NAMES = {"A_raw": "untouched findings", "A_original": "all sentences re-joined",
             "B": "evidence-aware removal", "C": "budget-matched random removal",
             "D": "prior-comparison-only removal", "E": "token-loss masking (text kept)"}
UNAVAILABLE = (C.REQUIRED_EVIDENCE_PRIOR_IMAGE, C.REQUIRED_EVIDENCE_CLINICAL_CONTEXT)


def analyse_sentences(text):
    """One record per sentence: its mention facts and the sentence-level cue.

    class: 'no_fact' (no observation, no unavailable cue) | 'comparison_only'
    (an unavailable cue and NO observation: nothing about a finding is lost if
    the sentence is removed) | 'mixed' (an unavailable cue AND an observation:
    the finding claim is available and is preserved) | 'available_or_unknown'."""
    out = []
    for i, sent in enumerate(split_sentences(text)):
        cue = EA.required_evidence(sent, None)      # keyword cues -> prior / clinical, else unknown
        cue_unavailable = cue in UNAVAILABLE
        facts = []
        for m in extract_condition_mentions(sent):
            facts.append({"condition": m["cond"], "polarity": m["polarity"],
                          # what the SENTENCE additionally needs (the comparison / history claim)
                          "required_evidence": cue,
                          "evidence_availability": (C.EVIDENCE_UNAVAILABLE if cue_unavailable
                                                    else C.EVIDENCE_AVAILABLE)})
        if not facts:
            cls = "comparison_only" if cue_unavailable else "no_fact"
        else:
            cls = "mixed" if cue_unavailable else "available_or_unknown"
        out.append({"index": i, "text": sent, "facts": facts, "class": cls, "cue": cue})
    return out


def _removable(rec, prior_only=False):
    """Only a comparison-only sentence is removable; it never holds a finding."""
    if rec["class"] != "comparison_only":
        return False
    return rec["cue"] == C.REQUIRED_EVIDENCE_PRIOR_IMAGE if prior_only else True


def _present_mentions(records):
    return Counter(f["condition"] for r in records for f in r["facts"]
                   if f["polarity"] == C.POLARITY_PRESENT)


def _tokens(text, tokenizer):
    if tokenizer is None:
        return text.split()
    return tokenizer(text, add_special_tokens=False).input_ids


def _norm(text):
    return " ".join((text or "").split())


def _sentence_span(text, sentence):
    """Character span of `sentence` in `text`, whitespace-insensitively."""
    m = re.search(r"\s+".join(map(re.escape, sentence.split())), text)
    return tuple(m.span()) if m else None


def token_weights(text, sentences, tokenizer):
    """Per-token weights of `text` with 0 on the tokens of `sentences`.

    Needs offset mappings (a fast tokenizer); a tokenizer without them, or a
    sentence that cannot be located, makes the mapping UNRELIABLE and raises:
    the masking arm is blocked rather than masking a wrong range. Every masked
    sentence's tokens are decoded back and compared with the sentence.
    """
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    offsets = getattr(enc, "offset_mapping", None)
    ids = getattr(enc, "input_ids", None)
    try:                                    # mapping-style tokenizers (BatchFeature / dict)
        if offsets is None:
            offsets = enc["offset_mapping"]
        if ids is None:
            ids = enc["input_ids"]
    except (KeyError, TypeError, IndexError):
        pass
    enc0 = (getattr(enc, "encodings", None) or [None])[0]
    if offsets is None and enc0 is not None:
        offsets = getattr(enc0, "offsets", None)
    if offsets is None or ids is None:
        raise RuntimeError("BLOCKED: the tokenizer gives no offset mapping, so token spans "
                           "cannot be mapped reliably")
    weights = [1.0] * len(ids)
    for sent in sentences:
        span = _sentence_span(text, sent)
        if span is None:
            raise RuntimeError("BLOCKED: a sentence to mask was not found in the text")
        cs, ce = span
        hit = [t for t, (s, e) in enumerate(offsets) if s < ce and e > cs]
        if not hit:
            raise RuntimeError("BLOCKED: a sentence to mask covers no token")
        for t in hit:
            weights[t] = 0.0
        # each sentence is verified on its own: decoding several masked sentences in
        # one go concatenates them without the separator, which proves nothing
        if _norm(tokenizer.decode([ids[t] for t in hit])) != _norm(sent):
            raise RuntimeError("BLOCKED: masked tokens do not decode back to the masked sentence "
                               f"{sent!r}")
    return weights


def transform(entry, arm, seed=2026, tokenizer=None, allow_unaudited_spans=False):
    """Transformed target of one study + its audit record (see the module docstring)."""
    if arm not in ARMS:
        raise ValueError(f"unknown M2 arm {arm!r}; choose from {ARMS}")
    text = entry.report["findings"] or ""
    base = {"study_id": entry.study_id, "arm": arm, "arm_name": ARM_NAMES[arm],
            "original_id": f"{entry.study_id}:findings",
            "transformed_id": f"{entry.study_id}:findings:{arm}",
            "parser_version": PARSER_VERSION,
            "instrument": "rule parser + keyword evidence rules (unaudited)"}
    if arm == "A_raw":
        return {**base, "target_text": text, "loss_weights": None, "removed": [], "n_removed": 0}
    sents = analyse_sentences(text)
    full = " ".join(r["text"] for r in sents)
    if arm == "A_original":
        return {**base, "target_text": full, "loss_weights": None, "removed": [], "n_removed": 0,
                "n_sentences": len(sents)}
    evidence_removed = [r for r in sents if _removable(r)]
    prior_removed = [r for r in sents if _removable(r, prior_only=True)]
    mixed_kept = [r["text"] for r in sents if r["class"] == "mixed"]
    if arm == "B":
        removed = evidence_removed
    elif arm == "D":
        removed = prior_removed
    elif arm == "C":                                  # budget matched to arm B (sentence count)
        budget = len(evidence_removed)
        fact_bearing = [r for r in sents if r["facts"]]
        # crc32, not hash(): the result must not depend on the process's hash seed
        rng = np.random.default_rng(int(seed) * 1_000_003 + zlib.crc32(entry.study_id.encode()))
        order = [fact_bearing[i] for i in rng.permutation(len(fact_bearing))]
        removed = order[:budget]
    elif arm == "E":
        if not allow_unaudited_spans:
            raise RuntimeError("BLOCKED: the token-masking arm needs reliable span mapping; the "
                               "sentence evidence rules are unaudited (pass "
                               "allow_unaudited_spans=True only for a plumbing check)")
        removed = evidence_removed
    else:
        removed = []
    removed_idx = {r["index"] for r in removed}
    retained = [r for r in sents if r["index"] not in removed_idx]
    rec = {
        **base,
        "target_text": text if arm == "E" else " ".join(r["text"] for r in retained),
        "loss_weights": (token_weights(text, [r["text"] for r in removed], tokenizer)
                         if arm == "E" and removed else ([1.0] * len(_tokens(text, tokenizer))
                                                         if arm == "E" else None)),
        "removed": [{"index": r["index"], "text": r["text"], "class": r["class"], "facts": r["facts"]}
                    for r in removed],
        "retained": [r["text"] for r in retained],
        "n_removed": len(removed), "n_retained": len(retained), "n_sentences": len(sents),
        "removed_tokens": sum(len(_tokens(r["text"], tokenizer)) for r in removed),
        "retained_tokens": sum(len(_tokens(r["text"], tokenizer)) for r in retained),
        "mixed_sentences_kept": mixed_kept,
        "filtering_reasons": sorted({f"{r['cue']}:unavailable" for r in removed}),
        "evidence_provenance": [{"sentence_index": r["index"], "cue": r["cue"],
                                 "class": r["class"]} for r in removed],
        "present_mentions_removed": dict(_present_mentions(removed)),
        "disease_distribution": {"before": dict(_present_mentions(sents)),
                                 "after": dict(_present_mentions(retained))},
        "flags": (["masked text remains visible to later teacher-forced tokens"]
                  if arm == "E" else []) + (["random arm: sentence budget = arm B; removes facts "
                                            "whereas arm B removes none"] if arm == "C" else []),
    }
    return rec


def apply_report_source(instances, cfg, entries_by_study, seed=2026, tokenizer=None,
                        allow_unaudited_spans=False, log=print):
    """Replace the report targets of `instances` (task report_sft) according to
    `cfg` = {"arm": ..., "seed": ...}. Returns (instances, audit records)."""
    arm = cfg.get("arm", "A_raw")
    out, audit = [], []
    for inst in instances:
        inst = dict(inst)
        if inst.get("task") == "report_sft":
            rec = transform(entries_by_study[inst["study_id"]], arm, seed=seed, tokenizer=tokenizer,
                            allow_unaudited_spans=allow_unaudited_spans)
            if rec["target_text"].strip():
                inst["reference"] = rec["target_text"]
                inst["transformed_id"] = rec["transformed_id"]
            if rec.get("loss_weights") is not None:
                inst["target_weights"] = rec["loss_weights"]
            rec.pop("target_text", None)
            rec.pop("loss_weights", None)
            audit.append(rec)
        out.append(inst)
    return out, audit


def summarize_audit(audit):
    """Counts over many transformation records (what an arm did to a corpus)."""
    if not audit:
        return {"n_studies": 0}
    dropped = Counter()
    for a in audit:
        dropped.update({k: v for k, v in a["disease_distribution"]["before"].items()
                        if a["disease_distribution"]["after"].get(k, 0) < v})
    return {"n_studies": len(audit),
            "n_removed_sentences": sum(a["n_removed"] for a in audit),
            "studies_with_removal": sum(a["n_removed"] > 0 for a in audit),
            "n_retained_sentences": sum(a["n_retained"] for a in audit),
            "removed_tokens": sum(a["removed_tokens"] for a in audit),
            "retained_tokens": sum(a["retained_tokens"] for a in audit),
            "n_mixed_sentences_kept": sum(len(a["mixed_sentences_kept"]) for a in audit),
            "present_mentions_dropped": dict(dropped),
            "filtering_reasons": dict(Counter(r for a in audit for r in a["filtering_reasons"]))}


__all__ = ["ARMS", "ARM_NAMES", "analyse_sentences", "token_weights", "transform",
           "apply_report_source", "summarize_audit"]
