"""Fact cache contract (review MJ-04): records are merged, never dropped, and
a cache from another extractor version / source manifest is rebuilt."""
import json

import pytest

from conftest import make_entry
from factroute.data.fact_extractor import (ReportMentionExtractor, extract_and_cache,
                                           read_fact_cache)


def entries(n, offset=0):
    return [make_entry(study=f"s{i}", patient=f"p{i}", report={"findings": f"No effusion {i}.",
                                                                "impression": ""})
            for i in range(offset, offset + n)]


def test_second_call_keeps_earlier_records(tmp_path):
    cache = str(tmp_path / "c.jsonl")
    ex = ReportMentionExtractor()
    recs, new = extract_and_cache(entries(10), ex, cache)
    assert len(recs) == 10 and new == 10
    recs, new = extract_and_cache(entries(10, 20), ex, cache)        # v1 dropped the first 10
    assert len(recs) == 20 and new == 10
    assert {r["study_id"] for r in recs} >= {"s0", "s29"}
    recs, new = extract_and_cache(entries(5), ex, cache)
    assert new == 0 and len(recs) == 20


def test_stale_provenance_is_rebuilt_not_reused(tmp_path):
    cache = str(tmp_path / "c.jsonl")
    ex = ReportMentionExtractor()
    extract_and_cache(entries(3), ex, cache, log=lambda *_: None)
    ex.provenance["extractor_version"] = "other"
    recs, new = extract_and_cache(entries(2), ex, cache, log=lambda *_: None)
    assert len(recs) == 2 and new == 2                             # all re-extracted
    ex = ReportMentionExtractor()
    extract_and_cache(entries(3), ex, cache, log=lambda *_: None, cache_key={"manifest_sha1": "a"})
    recs, new = extract_and_cache(entries(3), ex, cache, log=lambda *_: None,
                                  cache_key={"manifest_sha1": "b"})
    assert new == 3                                                 # source changed


def test_facts_carry_provenance_and_parser_version(tmp_path):
    cache = str(tmp_path / "c.jsonl")
    ex = ReportMentionExtractor()
    recs, _ = extract_and_cache(entries(1), ex, cache)
    f = recs[0]["facts"][0]
    assert f["annotation_provenance"]["extractor_version"] == ex.provenance["extractor_version"]
    assert f["annotation_provenance"]["configuration_hash"] == ex.provenance["configuration_hash"]


def test_legacy_cache_without_sidecar_is_refused(tmp_path):
    legacy = tmp_path / "legacy.jsonl"
    legacy.write_text(json.dumps({"study_id": "s1", "facts": []}) + "\n")
    with pytest.raises(FileNotFoundError):
        read_fact_cache(str(legacy))
    with open(str(legacy) + ".provenance.json", "w") as f:
        json.dump({"cache_format": 2, "provenance": {}}, f)
    assert read_fact_cache(str(legacy))[0]["study_id"] == "s1"
