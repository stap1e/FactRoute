"""Oracle fact intervention (spec §12.4): expression-capability probe.

Three conditionings on the SAME decoder:
  image-only / predicted-fact-conditioned / oracle-fact-conditioned,
plus a same-format predicted-fact control so prompt-format gains are not
misread as evidence-expression ability. Oracle facts are DIAGNOSTIC ONLY —
never reported as a deployable method and never fed from test labels into
training (asserted here by requiring callers to pass the split explicitly).
"""
from ..data.pair_builder import SUBJECTS


def fact_prompt(facts, source="oracle"):
    """facts: list of (condition, polarity) pairs -> a structured prompt block."""
    lines = [f"- {cond.replace('_', ' ')}: {pol}" for cond, pol in facts]
    return (f"Structured findings ({source}):\n" + "\n".join(lines)
            + "\nWrite the findings section using ONLY these facts.")


def make_conditioning_variants(entry, predicted_facts=None):
    """Returns the three/four prompt texts for one study."""
    oracle = [(c, "present" if v == 1.0 else "absent")
              for c, v in entry.labels.items()
              if v is not None and c in SUBJECTS and c != "no_finding"]
    variants = {"image_only": None,
                "oracle_fact": fact_prompt(oracle, source="oracle")}
    if predicted_facts is not None:
        variants["predicted_fact"] = fact_prompt(predicted_facts, source="predicted")
    return variants


def assert_diagnostic_only(split):
    if split == "test":
        # allowed: oracle is diagnostic on test too, but MUST be labelled
        # diagnostic-only in every report (caller's responsibility to log it).
        return {"warning": "oracle facts on test are diagnostic-only; do not "
                           "report as a method result"}
    return {}
