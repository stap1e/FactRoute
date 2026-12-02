# Data protocol

## Splits (spec §5.2)

| dataset | train | val | test | patients | check |
|---|---|---|---|---|---|
| MIMIC-CXR | 145,471 | 1,151 | 2,210 | 58,595/448/285 | patient-disjoint ✓ (`split_audit.json`) |
| IU X-Ray | 2,069 | 296 | 590 | 2,955 (1 study each) | patient-disjoint ✓ |

* Splits come from the source annotation — FactRoute NEVER re-splits. Disjointness
  is re-verified at manifest build time (`factroute.data.manifests.audit_splits`);
  a test asserts the audit catches overlap when injected.
* **Split provenance (verified 2026-12-01, `docs/phase2_repository_audit.md`):**
  the MIMIC-CXR split IS the official record split — every one of the 148,832
  studies matches `mimic-cxr-2.0.0-split.csv` (train 145,471 / val 1,151 /
  test 2,210; `label_source_audit.json` next to the manifests). IU X-ray has NO
  official split: the annotation carries the de facto split of its source
  (patient-disjoint, 0 overlaps, provenance unverified) — it is not called
  "official".
* Study unit: MIMIC rows are studies with exactly ONE image (frontal-
  representative format, verified {1: 148,832}; views PA 71,055 / AP 77,777);
  **IU X-Ray rows carry TWO images per study (frontal+lateral, verified
  {2: 2,955})** — probes pool a study's images; the multi-image chat path is
  exercised by IU. The IU `views` field is ONE row-level `ViewPosition` copied
  onto both images (5,910 × "PA"): it is not per-image truth and must not be
  used to select views.
* Test split usage is blocked for: hyperparameter tuning, routing, negative
  sampling (mention-fact extraction on test needs `--allow-test`), model
  selection, repair-matrix learning, threshold selection. The H3 gate refuses
  transitions carrying `split: "test"`; the router refuses a non-calibration
  split. Selection code paths take only train/val.

## Labels & facts

* Source labels: CheXpert-labeler floats per study, verified domain
  **{1.0 positive, 0.0 NEGATED-OR-UNLABELLED, -1.0 uncertain}** (no NaN cell
  exists in either file; the annotation folds the labeler's blank into 0.0).
  Stored as `labels[cond]`; `None` = no label. `-1.0` is supervised as
  UNCERTAIN — never as NO/absent.
* **A stored 0.0 is not a clinical negative.** `ManifestEntry.explicit_labels`
  holds the official `mimic-cxr-2.0.0-chexpert.csv` row (MIMIC only; joined for
  148,832 / 148,832 studies, 0 contradicting cells): `0.0` there = a NEGATED
  mention, blank = NO polarity — which is NOT "unmentioned": the labeler leaves
  many plainly negated findings blank. `data.label_semantics.resolve_label`
  turns both sources into a clinical polarity; only an explicit negative backs
  a NO target. IU X-ray has no explicit-negative source, so it has no NO
  target. Counts, rules and limits: `docs/fact_label_semantics_audit.md`.
* Two fact extractors (§6.1):
  - `ConditionFactExtractor` — the 14 categorical facts from stored labels
    (mechanism experiments);
  - `ReportMentionExtractor` — rule-based sentence-level mentions (negation/
    uncertainty cues, laterality regex), `extraction_confidence=0.6`.
  Both cache to `<outputs_root>/facts/*.jsonl` keyed by study + provenance
  (extractor version, rule-set hash, manifest sha1); a cache whose provenance
  does not match is rebuilt, never reused. **Unaudited extraction is never
  treated as noise-free ground truth.**
* Parser validity (automatic check against the label sources on 4,000 MIMIC
  train reports, parser v2, `scripts/audit_labels.py --parser-audit 4000`):
  PRESENT mentions P=0.561 / R=0.485; the parser's negated mentions coincide
  with a labeler negation in only 12.5 % of cases. These are NOT a human audit.
  A stratified 100-mention audit sample is drawn and waiting for a reviewer
  (`scripts/prepare_parser_audit.py`, status PENDING); until it is scored, no
  scientific claim may rest on parser output (M1, M2, fact metrics, the
  hallucination taxonomy, candidate failure states).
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
