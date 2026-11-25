# Data protocol

## Splits (spec §5.2)

| dataset | train | val | test | patients | check |
|---|---|---|---|---|---|
| MIMIC-CXR | 145,471 | 1,151 | 2,210 | 58,595/448/285 | patient-disjoint ✓ (`split_audit.json`) |
| IU X-Ray | 2,069 | 296 | 590 | 2,955 (1 study each) | patient-disjoint ✓ |

* Splits come from the official split as shipped in the source annotation —
  FactRoute NEVER re-splits. Disjointness is re-verified at manifest build
  time (`factroute.data.manifests.audit_splits`); a test asserts the audit
  catches overlap when injected.
* Study unit: MIMIC rows are studies with exactly ONE image (frontal-
  representative format, verified {1: 148,832}); **IU X-Ray rows carry TWO
  images per study (frontal+lateral, verified {2: 2,955})** — probes pool a
  study's images; the multi-image chat path is exercised by IU.
* Test split usage is blocked for: hyperparameter tuning, routing, negative
  sampling (mention-fact extraction on test needs `--allow-test`), model
  selection, repair-matrix learning, threshold selection. The H3 gate refuses
  transitions carrying `split: "test"`; the router refuses a non-calibration
  split. Selection code paths take only train/val.

## Labels & facts

* Source labels: CheXpert-labeler floats per study, verified domain
  **{1.0 positive, 0.0 negative-or-unmentioned, -1.0 uncertain}** (no NaN cell
  exists in either file; "blank" is folded into 0.0 at the source and cannot be
  separated from a real negative). Stored as `labels[cond]`; `None` = no label.
  `-1.0` is supervised as UNCERTAIN / polarity=uncertain — never as NO/absent
  (constants.label_state enforces the domain; MIMIC train holds 40,652 such
  cells). See docs/independent_code_review.md CR-03.
* Two fact extractors (§6.1):
  - `ConditionFactExtractor` — the 14 categorical facts from stored labels
    (mechanism experiments);
  - `ReportMentionExtractor` — rule-based sentence-level mentions (negation/
    uncertainty cues, laterality regex), `extraction_confidence=0.6`.
  Both cache to `<outputs_root>/facts/*.jsonl` keyed by study + provenance
  (extractor version, rule-set hash, manifest sha1); a cache whose provenance
  does not match is rebuilt, never reused. **Unaudited extraction is never
  treated as noise-free ground truth.**
* Parser validity (measured against the stored labeler on 4,000 MIMIC train
  reports, parser v2): PRESENT mentions P=0.56 / R=0.49. M1 numbers must carry
  this caveat; a human audit of ~100 mentions is advised before full-scale M1.
* Evidence states (§6): polarity present/absent/uncertain; mention
  mentioned/absent/unmentioned (UNMENTIONED ≠ ABSENT); availability
  available/unavailable/unknown. **Sufficiency stays Unknown** — the rules
  measure availability, never image identifiability.
* Mention-fact extraction on the **test** split requires `--allow-test`
  (evaluation-only use): test facts feed negative sampling, which the protocol
  blocks on test.

## Report protocol

Main: `Current Image(s) -> Findings` (no clinical context in this source).
Clinical-context and Findings+Impression protocols are schema-supported but
NOT runnable on this source (context fields empty) — reported per-protocol,
never mixed.

## Pre-training exposure risk (spec §20)

MedGemma 1.5's public training data includes **MIMIC-CXR (images and
reports)**, MS-CXR-T, ChestX-ray14, SLAKE, VQA-RAD, Chest ImaGenome etc.
(local model card); proprietary datasets are undescribed. FactRoute therefore
claims NOTHING about backbone novelty on MIMIC — including on its test split,
which may literally have been seen; B0 absolute levels and probe accuracies on
MIMIC are lower bounds on memorisation-inflated performance. **IU X-Ray is NOT
listed among the public training sources** (proprietary exposure unknowable),
so it stays the external-validation set, with that caveat attached.
Only downstream adaptation effects are claimed, without extra spatial
annotation.

## Leakage checks implemented

* `tests/test_data_leakage.py`: split audit, study-level sampling integrity,
  reference-never-in-input, prediction schema, router test-set assertion,
  state-memory no-future-info assertion.
* `factroute.data.sampler.seeded_study_split`: image-level splitting of one
  study across folds is impossible by construction.
