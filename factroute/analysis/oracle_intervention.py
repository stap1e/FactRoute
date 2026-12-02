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
from ..data import label_semantics as LS
from ..data.claim_text import SUBJECTS

_POLARITY_WORD = {LS.POSITIVE: C.POLARITY_PRESENT, LS.NEGATIVE: C.POLARITY_ABSENT,
                  LS.UNCERTAIN: C.POLARITY_UNCERTAIN}


def fact_prompt(facts, source="oracle"):
    """facts: list of (condition, polarity) pairs -> a structured prompt block."""
    lines = [f"- {cond.replace('_', ' ')}: {pol}" for cond, pol in facts]
    return (f"Structured findings ({source}):\n" + "\n".join(lines)
            + "\nWrite the findings section using ONLY these facts.")


def oracle_facts(entry):
    """(condition, polarity) from the study's label sources, in FactRecord terms.

    Only cells with a STATED clinical polarity enter (positive, EXPLICIT negative,
    uncertain); unlabelled and unresolved cells are left out — the oracle never
    asserts "absent" for a finding the reference does not mention (v1 did, for
    every stored 0.0).
    """
    return [(l.entity, _POLARITY_WORD[l.polarity]) for l in LS.labelled_cells(entry)
            if l.polarity != LS.UNKNOWN and l.entity in SUBJECTS and l.entity != "no_finding"]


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
