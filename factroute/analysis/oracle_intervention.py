"""Oracle fact intervention (spec §12.4): expression-capability probe.

Three conditionings on the SAME decoder:
  image-only / predicted-fact-conditioned / oracle-fact-conditioned,
plus a same-format predicted-fact control so prompt-format gains are not
misread as evidence-expression ability.

Oracle facts come from the REFERENCE labels of the study, so they are
DIAGNOSTIC ONLY: never a deployable method, never a training input, and every
result carries `diagnostic_only=True`. `assert_diagnostic_only` REFUSES the
test split unless the caller passes `allow_test_diagnostic=True` explicitly
(v1 only returned a warning dict that callers could ignore — review MJ-16).
"""
from .. import constants as C
from ..data.claim_text import SUBJECTS

_POLARITY_WORD = {"positive": C.POLARITY_PRESENT, "negative": C.POLARITY_ABSENT,
                  "uncertain": C.POLARITY_UNCERTAIN}


def fact_prompt(facts, source="oracle"):
    """facts: list of (condition, polarity) pairs -> a structured prompt block."""
    lines = [f"- {cond.replace('_', ' ')}: {pol}" for cond, pol in facts]
    return (f"Structured findings ({source}):\n" + "\n".join(lines)
            + "\nWrite the findings section using ONLY these facts.")


def oracle_facts(entry):
    """(condition, polarity) from the stored labels; -1.0 stays UNCERTAIN."""
    out = []
    for cond, v in entry.labels.items():
        state = C.label_state(v)
        if state is not None and cond in SUBJECTS and cond != "no_finding":
            out.append((cond, _POLARITY_WORD[state]))
    return out


def make_conditioning_variants(entry, predicted_facts=None):
    """Returns the prompt texts (or None for image-only) for one study."""
    variants = {"image_only": None,
                "oracle_fact": fact_prompt(oracle_facts(entry), source="oracle")}
    if predicted_facts is not None:
        variants["predicted_fact"] = fact_prompt(predicted_facts, source="predicted")
    return variants


def assert_diagnostic_only(split, allow_test_diagnostic=False):
    """Guard: oracle facts on the test split need an explicit opt-in."""
    if split == "test" and not allow_test_diagnostic:
        raise ValueError(
            "oracle facts on the test split are diagnostic-only; pass "
            "allow_test_diagnostic=True and label every output diagnostic_only")
    return {"diagnostic_only": True, "split": split,
            "test_used": split == "test"}
