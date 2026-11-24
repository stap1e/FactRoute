# Data protocol

## Splits (spec §5.2)

| dataset | train | val | test | patients | check |
|---|---|---|---|---|---|
| MIMIC-CXR | 145,471 | 1,151 | 2,210 | 58,595/448/285 | patient-disjoint ✓ (`split_audit.json`) |
| IU X-Ray | 2,069 | 296 | 590 | Chen public split | patient-disjoint ✓ |

* Splits come from the official split as shipped in the source annotation —
  FactRoute NEVER re-splits. Disjointness is re-verified at manifest build
  time (`factroute.data.manifests.audit_splits`); a test asserts the audit
  catches overlap when injected.
* Study unit: rows are studies with exactly ONE image (source is a
  frontal-representative format; verified: image-count distribution = {1: n}).
  The multi-image interface exists but is unexercised by this source.
* Test split usage is blocked for: hyperparameter tuning, routing, negative
  sampling, model selection, repair-matrix learning, threshold selection
  (enforced structurally: all selection code paths take only train/val).

## Labels & facts

* Source labels: CheXpert-labeler floats per study (1.0 positive, 0.0
  negative, NaN blank). Stored as `labels[cond] ∈ {1.0, 0.0, None}`.
* Two fact extractors (§6.1):
  - `ConditionFactExtractor` — the 14 categorical facts from stored labels
    (mechanism experiments);
  - `ReportMentionExtractor` — rule-based sentence-level mentions
    (negation/uncertainty cues, laterality regex), `extraction_confidence=0.6`.
  Both cache to `outputs/facts/*.jsonl` keyed by study and record
  `annotation_provenance` (name/version/checkpoint/config-hash/timestamp).
  **Unaudited extraction is never treated as noise-free ground truth.**
* Evidence states (§6): polarity present/absent/uncertain; mention
  mentioned/absent/unmentioned (UNMENTIONED ≠ ABSENT); availability
  available/unavailable/unknown. **Sufficiency stays Unknown** — the rules
  measure availability, never image identifiability.

## Report protocol

Main: `Current Image(s) -> Findings` (no clinical context in this source).
Clinical-context and Findings+Impression protocols are schema-supported but
NOT runnable on this source (context fields empty) — reported per-protocol,
never mixed.

## Pre-training exposure risk (spec §20)

MedGemma 1.5 official training data includes MIMIC-CXR-derived corpora.
FactRoute therefore claims NOTHING about backbone novelty on these datasets;
only downstream adaptation effects, without extra spatial annotation.
This repo's contribution claim is limited accordingly.

## Leakage checks implemented

* `tests/test_data_leakage.py`: split audit, study-level sampling integrity,
  reference-never-in-input, prediction schema, router test-set assertion,
  state-memory no-future-info assertion.
* `factroute.data.sampler.seeded_study_split`: image-level splitting of one
  study across folds is impossible by construction.
