"""Rule-based report parser (review CR-04, MJ-13).

Pins the sentence-splitting contract (hard line wraps are whitespace) and the
polarity rules. The parser stays a coarse instrument: P=0.56 / R=0.49 against
the stored labeler for positive mentions on 4,000 MIMIC train reports.
"""
import pytest

from factroute.data.report_parser import (split_sentences, parse_report,
                                          extract_condition_mentions, sentence_polarity,
                                          PARSER_VERSION)
from factroute.data.fact_extractor import ReportMentionExtractor


def polos(text):
    return {(m["cond"], m["polarity"]) for m in parse_report(text)[0]}


def test_hard_line_wrap_is_not_a_sentence_boundary():
    wrapped = "Portable AP chest radiograph.  The lungs are well expanded without\n" \
              " focal consolidation, pleural effusion or pneumothorax.  The heart is normal."
    assert polos(wrapped) == {("consolidation", "absent"), ("pleural_effusion", "absent"),
                              ("pneumothorax", "absent")}     # v1: all three PRESENT
    assert split_sentences("B is seen more\n often than not.\n\nC is clear.") == \
        ["B is seen more often than not.", "C is clear."]


def test_punctuation_and_blank_lines_still_split():
    sents = split_sentences("A. B\n\nC.\r\nD.")
    assert sents == ["A.", "B", "C.", "D."]
    assert polos("The lungs are clear of consolidation. Effusion is present.") == \
        {("consolidation", "absent"), ("pleural_effusion", "present")}


def test_wrapped_continuation_with_capital_letter():
    text = "No evidence of\n CHF or pleural effusion."
    assert polos(text) == {("pleural_effusion", "absent")}   # "CHF" matches no pattern


def test_hedges_are_uncertain_not_absent():
    assert sentence_polarity("Pneumonia cannot be ruled out.")[0] == "uncertain"
    assert sentence_polarity("Effusion not excluded.")[0] == "uncertain"
    assert sentence_polarity("We cannot entirely exclude a fracture.")[0] == "uncertain"
    assert sentence_polarity("Fracture is ruled out.")[0] == "absent"      # a real negation


def test_no_finding_phrase_asserts_its_presence():
    m = extract_condition_mentions("No acute cardiopulmonary abnormality.")[0]
    assert (m["cond"], m["polarity"]) == ("no_finding", "present")


def test_parser_version_feeds_the_cache_provenance():
    assert PARSER_VERSION == "v2"
    a, b = ReportMentionExtractor(), ReportMentionExtractor()
    assert a.provenance == b.provenance and b.provenance["extractor_version"] == PARSER_VERSION
    assert len(b.provenance["configuration_hash"]) == 12
