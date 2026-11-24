"""Fact schema invariants (spec §6)."""
import pytest

from conftest import make_fact
from factroute.data.schemas import FactRecord, fact_source_distribution


def test_roundtrip():
    f = make_fact()
    g = FactRecord.from_dict(f.to_dict())
    assert g == f


def test_unmentioned_is_not_absent():
    un = make_fact(mention_status="unmentioned", polarity="uncertain")
    ab = make_fact(mention_status="mentioned", polarity="absent")
    assert (un.mention_status, un.polarity) != (ab.mention_status, ab.polarity)


def test_bad_polarity_rejected():
    with pytest.raises(ValueError):
        make_fact(polarity="definitely")


def test_missing_provenance_rejected():
    with pytest.raises(ValueError):
        make_fact(annotation_provenance={})


def test_evidence_unknown_preserved():
    f = make_fact(evidence_availability="unknown", evidence_sufficiency="unknown")
    assert f.evidence_sufficiency == "unknown"


def test_source_distribution_counts():
    fs = [make_fact(), make_fact(),
          make_fact(required_evidence="prior_image", evidence_availability="unavailable")]
    d = fact_source_distribution(fs)
    assert d["current_image|available"] == 2
    assert d["prior_image|unavailable"] == 1
