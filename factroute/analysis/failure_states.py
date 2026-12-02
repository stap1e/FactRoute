"""Candidate failure states from three independent instruments (task C).

Instruments, per (study, observation), each one of True (correct), False
(incorrect) or None (not measured / abstained):
  probe     an independent linear probe on frozen vision features says the
            label ("is the information decodable from the visual representation?")
  decision  the model's own fact answer (sequence-scored YES / NO / UNCERTAIN)
            matches the label ("does the model use it?")
  report    the generated report states the finding with the right polarity
            ("does the model express it?")

Candidate states (spec §9; every one is a CANDIDATE mechanism):
  acquisition failure   probe wrong AND decision wrong
  utilization failure   probe right, decision wrong
  expression failure    probe right, decision right, report wrong or omitted
  mastered              probe right, decision right, report right
  unknown               anything else: an instrument is missing, the label or
                        the probe is unreliable, or the measurements conflict
                        (e.g. probe wrong but decision right: the probe may have
                        hit its limit or the model used a shortcut)

No fact is forced into a failure category: everything that does not match a
rule is `unknown` with the reason recorded. `soft_assignment` additionally
gives path strengths from instrument confidences and flags an assignment as
uncertain when no path dominates. Image interventions (M0) and fact injection
(task G) are the experiments that can strengthen or refute a candidate state.
"""
from collections import Counter

STATES = ("acquisition_failure_candidate", "utilization_failure_candidate",
          "expression_failure_candidate", "mastered_candidate", "unknown")
INSTRUMENTS = ("probe", "decision", "report")


def _check(name, value):
    if value is not None and not isinstance(value, bool):
        raise ValueError(f"instrument {name!r} must be True, False or None (got {value!r})")


def candidate_state(probe, decision, report, *, label_reliable=True, probe_reliable=True):
    """Hard candidate state of one (study, observation)."""
    for name, v in zip(INSTRUMENTS, (probe, decision, report)):
        _check(name, v)
    inst = {"probe": probe, "decision": decision, "report": report}
    unknown = lambda reason: {"state": "unknown", "reason": reason, "instruments": inst}  # noqa: E731
    if not label_reliable:
        return unknown("unreliable_label")
    missing = [n for n, v in inst.items() if v is None]
    if missing:
        return unknown("instrument_missing:" + "+".join(missing))
    if probe is False:
        if not probe_reliable:
            return unknown("unreliable_probe")
        if decision is False:
            return {"state": "acquisition_failure_candidate", "reason": "probe and decision wrong",
                    "instruments": inst}
        return unknown("conflicting_measurements: decision right although the probe missed")
    if decision is False:
        return {"state": "utilization_failure_candidate", "reason": "probe right, decision wrong",
                "instruments": inst}
    if report is False:
        return {"state": "expression_failure_candidate", "reason": "probe and decision right, "
                "report wrong or omitted", "instruments": inst}
    return {"state": "mastered_candidate", "reason": "all instruments agree", "instruments": inst}


def soft_assignment(probe_p, decision_p, report_p, margin=0.6):
    """Path strengths from the instruments' confidences P(instrument is right).

    The four paths partition the outcomes, so their strengths sum to 1. The
    leading state is reported only when its strength reaches `margin`;
    otherwise the assignment is `unknown` and flagged uncertain.
    """
    for name, p in (("probe", probe_p), ("decision", decision_p), ("report", report_p)):
        if not 0.0 <= float(p) <= 1.0:
            raise ValueError(f"confidence {name}={p} is not a probability")
    paths = {"acquisition_failure_candidate": (1 - probe_p) * (1 - decision_p),
             "utilization_failure_candidate": probe_p * (1 - decision_p),
             "expression_failure_candidate": probe_p * decision_p * (1 - report_p),
             "mastered_candidate": probe_p * decision_p * report_p}
    total = sum(paths.values()) or 1.0
    strengths = {k: round(v / total, 4) for k, v in paths.items()}
    top = max(strengths, key=strengths.get)
    return {"strengths": strengths, "leading_state": top if strengths[top] >= margin else "unknown",
            "uncertain": strengths[top] < margin, "margin": margin}


def classify(rows):
    """Candidate states of many rows -> counts by state and by reason.

    rows: [{study_id, observation, probe, decision, report, label_reliable?,
    probe_reliable?}] -> {"n", "by_state", "by_reason", "unknown_reasons",
    "instrument_missing"} with every one of STATES present in the counts.
    """
    by_state, by_reason, missing = Counter(), Counter(), Counter()
    for r in rows:
        res = candidate_state(r.get("probe"), r.get("decision"), r.get("report"),
                              label_reliable=r.get("label_reliable", True),
                              probe_reliable=r.get("probe_reliable", True))
        by_state[res["state"]] += 1
        by_reason[res["reason"]] += 1
        if res["state"] == "unknown" and res["reason"].startswith("instrument_missing:"):
            for name in res["reason"].split(":", 1)[1].split("+"):
                missing[name] += 1
    n = len(rows)
    return {"n": n, "by_state": {s: by_state.get(s, 0) for s in STATES},
            "by_reason": dict(by_reason), "instrument_missing": dict(missing),
            "note": "candidate mechanisms, not confirmed causes"}


__all__ = ["STATES", "INSTRUMENTS", "candidate_state", "soft_assignment", "classify"]
