# Fact-label semantics audit (task A)

Status: IMPLEMENTED and unit-tested (tests/test_label_semantics.py, 19 new tests);
CPU suite 136 passed. Human audits: **PENDING**. Nothing here is image truth —
every label is report-derived weak supervision.

Artifacts (all numbers below are copied from these files, never hand-computed):

* `<outputs_root>/metrics/label_semantics_audit_mimic_cxr.json`
* `<outputs_root>/metrics/label_semantics_audit_iu_xray.json`
* `data/processed/mimic_cxr/label_source_audit.json` (written by `scripts/prepare_mimic.py`)

Reproduce:

```bash
python scripts/prepare_mimic.py                 # joins the official CheXpert table
python scripts/prepare_iu.py
python scripts/audit_labels.py --dataset mimic_cxr --parser-audit 4000
python scripts/audit_labels.py --dataset iu_xray --parser-audit 2069
```

## 1. What was wrong

The Chen-format annotation stores the CheXpert labeler's result with every
blank cell folded into `0.0`. The repository read a stored `0.0` as a clinical
negative: `fact_prediction` instances taught "NO" for every `0.0`, the oracle
intervention asserted "absent", the matched-pair helper used `0.0` studies as
negative images, and probes trained on `0.0` as class 0. On MIMIC-CXR that made
**1,713,390 of 1,772,315 training zeros (96.7 %)** — cells the labeler gave no
polarity — into negative supervision.

## 2. Sources and what they actually mean

| Source | `1.0` | `0.0` | `-1.0` | blank / `None` |
|---|---|---|---|---|
| Chen annotation (`labels`, MIMIC + IU) | positive | **negated OR unlabelled** (merged at the source) | uncertain | no label |
| Official `mimic-cxr-2.0.0-chexpert.csv` (`explicit_labels`, MIMIC only) | positive | **negated mention** (the labeler classified it as negated) | uncertain | **no polarity** |

Join quality (MIMIC, all 148,832 studies): every study has an official row;
`1.0` agrees with `1.0` in 229,688 cells, `-1.0` with `-1.0` in 41,864;
every stored `0.0` is an official `0.0` (60,295) or blank (1,751,801);
**0 contradictions**. The annotation is therefore the official table with
blanks replaced by `0.0`, and the official table recovers the negations.

**A blank official cell is NOT "unmentioned".** The labeler assigns no polarity
to many findings the report plainly negates: many single-clause negation
sentences (negation cue + finding name) are blank, while near-identical sentences
in other reports get `0.0`. The reproducible figure is in §7
(the rule parser's negated mentions coincide with a labeler negation in 12 % of
cases). Blank cells are consequently treated as **masked**, never as negatives
and never as a clean "unmentioned" set.

The official split (`mimic-cxr-2.0.0-split.csv`) was checked study by study:
train 145,471 / val 1,151 / test 2,210 all match (`all_match: true`). The MIMIC
split may be called the official record split. IU X-ray has no official split;
its split is the de facto one shipped in the annotation (Li et al. 2018 lineage),
patient-disjoint (0 overlaps) but of unverified provenance — it is not called
"official" anywhere in this repository.

## 3. Resolution and supervision eligibility

`factroute.data.label_semantics.resolve_label(entry, cond)` returns a `FactLabel`
with clinical polarity (positive / negative / uncertain / unknown), mention
status (mentioned / negated / unlabelled / unknown), label availability, the
label source, both source values, the evidence type and availability (input
side, independent of the polarity), and the rule that decided.

| stored | explicit | polarity | mention | fact-QA target | binary target | reason |
|---|---|---|---|---|---|---|
| `1.0` | — (or `1.0`) | positive | mentioned | YES | positive | `explicit_positive` |
| `-1.0` | — (or `-1.0`) | uncertain | mentioned | UNCERTAIN | masked | `uncertain_mention` |
| `0.0` | `0.0` | negative | negated | NO | negative | `explicit_negative` |
| `0.0` | blank | unknown | unlabelled | masked | masked | `masked_no_explicit_polarity` |
| `0.0` | no source | unknown | unknown | masked | masked | `masked_merged_zero` |
| `None` | — | unknown | unknown | masked | masked | `masked_no_label` |
| any | disagrees | unknown | unknown | masked | masked | `masked_source_conflict` |

Rules the resolver enforces:

* a NO target needs an explicit negative; a stored `0.0` alone never becomes one;
* masked cells are dropped from the objective, never relabelled;
* clinical uncertainty (a hedged statement) and evidence availability (what the
  model's input contains) are separate fields — an uncertain statement about the
  current image is not the same fact as a definite statement about a prior image;
* sources that disagree mask the cell;
* `no_finding` is read from its own label only (see §6);
* rule-parser mention facts never back a supervised target
  (`supervision.reason = rule_parser_unaudited`), and an entity stated with two
  definite polarities in one report is flagged `contradictory_mentions`.

`FactRecord` keeps its API and gains `label_source`, `label_available` and
`supervision`; its polarity domain gains `unknown`. `ManifestEntry` gains
`explicit_labels` (empty = no explicit source for that study); older manifests
still load.

## 4. Measured label provenance

**MIMIC-CXR** (explicit source covers 148,832 / 148,832 studies), cells:

| split | studies | positive | explicit negative | uncertain | masked (no polarity) | QA YES / NO / UNCERTAIN |
|---|---|---|---|---|---|---|
| train | 145,471 | 223,627 | 58,925 | 40,652 | 1,713,390 | 223,627 / 58,925 / 40,652 |
| val | 1,151 | 1,751 | 447 | 321 | 13,595 | 1,751 / 447 / 321 |
| test | 2,210 | 4,310 | 923 | 891 | 24,816 | 4,310 / 923 / 891 |

No merged-zero and no conflicting cell exists on MIMIC. Views: AP 77,777,
PA 71,055 (one frontal image per study).

**IU X-ray** (no explicit-negative source; stored domain `{1.0, 0.0}`), cells:

| split | studies | positive | masked (merged zero) | QA targets |
|---|---|---|---|---|
| train | 2,069 | 2,009 | 26,957 | YES 2,009 only |
| val | 296 | 289 | 3,855 | YES 289 only |
| test | 590 | 587 | 7,673 | YES 587 only |

IU therefore has **no eligible NO target and no binary negative**. Its `views`
field is a row-level `ViewPosition` copied onto both images of every study
(5,910 × "PA"); it is not per-image truth and must not be used to select views.

## 5. Supervision eligibility per observation (MIMIC train)

| observation | positive | explicit negative | uncertain |
|---|---|---|---|
| pneumothorax | 4,841 | 13,570 | 507 |
| pneumonia | 9,437 | 12,085 | 12,515 |
| edema | 13,391 | 9,082 | 7,547 |
| pleural_effusion | 24,037 | 8,260 | 3,480 |
| consolidation | 3,475 | 5,511 | 2,619 |
| cardiomegaly | 17,944 | 3,687 | 1,386 |
| enlarged_cardiomediastinum | 2,720 | 1,706 | 1,925 |
| lung_opacity | 29,534 | 1,793 | 2,348 |
| support_devices | 26,183 | 1,527 | 135 |
| fracture | 2,544 | 672 | 451 |
| atelectasis | 22,415 | 493 | 6,632 |
| lung_lesion | 3,586 | 484 | 680 |
| pleural_other | 939 | 55 | 427 |
| no_finding | 62,581 | 0 | 0 |

Explicit negatives are scarce for atelectasis, lung_lesion and pleural_other
(≤ 493 in train). Experiments that need positive–negative pairs (matched-pair
ranking, target sensitivity S_k) are restricted to observations with enough
negatives, and the restriction is decided from TRAIN counts only.

## 6. `no_finding`

* It is an ordinary label cell for the resolver and is never derived from the
  other observations (tested: its `FactLabel` is identical when the other labels
  change).
* The labeler never negates it (0 explicit negatives in MIMIC); its `0.0` cells
  (82,890 in train) are masked. A "NO" target for `no_finding` does not exist.
* It is not the complement of the other observations: 6,325 of its 62,581
  training positives (10.1 %) co-occur with another positive observation
  (IU: 16 of 744). Treating it as "no other finding positive" would mislabel
  those studies.

## 7. The rule parser against the label sources (automatic check, not an audit)

`scripts/audit_labels.py --parser-audit N`, report level, first N train reports:

| check | TP | FP | FN | precision | recall |
|---|---|---|---|---|---|
| MIMIC, PRESENT mentions vs positive labels (4,000 reports) | 3,084 | 2,410 | 3,273 | 0.561 | 0.485 |
| MIMIC, negated mentions vs explicit negatives (4,000 reports) | 985 | 6,917 | 572 | 0.125 | 0.633 |
| IU, PRESENT mentions vs positive labels (2,069 reports) | 699 | 230 | 1,310 | 0.752 | 0.348 |

The first row reproduces the review's P=0.56 / R=0.49 (review CR-04). The
second row is new: the parser's sentence-level negation cue and the labeler's
negation agree rarely — the parser fires on negations the labeler does not
record and on sentences where the cue negates something else. Neither
instrument measures negation well enough to back a target without validation.
For `no_finding` the parser's phrase rule fires almost nowhere the labeler sets
the observation (TP 4 / FN 1,669).

## 8. What this blocks or limits

1. **IU X-ray — BLOCKED for anything that needs a negative target** (matched
   pairs, ranking, binary probes, NO targets): there is no explicit-negative
   source. IU evaluation is limited to positive-vs-masked comparisons.
2. **Rule-parser-derived supervision — BLOCKED** pending a human audit of
   ~100 stratified mentions (polarity, negation, uncertainty, evidence
   requirement, span). This blocks B4 candidates and M2 span masking built on
   parser output.
3. **Precision of the labeler's `0.0` — UNVERIFIED by audit.** It is used as
   the explicit-negative source because the labeler classified the mention as
   negated; a human audit of ~100 sampled `0.0` cells is required before
   scientific claims rest on it. No precision figure is claimed.
4. **Blank cells are a mixture** (unmentioned or unrecognised negation/hedge);
   they are neither negatives nor a clean "unmentioned" population.
5. All labels are automated report-derived weak supervision, not image truth.

## 9. Code touched

* new `factroute/data/label_sources.py`, `factroute/data/label_semantics.py`,
  `scripts/audit_labels.py`
* `constants.py` (`0.0` → `merged_zero`; `POLARITY_UNKNOWN`,
  `MENTION_UNKNOWN`), `data/schemas.py`, `data/manifests.py`,
  `data/mimic_cxr.py`, `data/pair_builder.py`, `data/fact_extractor.py`
  (extractor version `chen_annotation_v3_explicit`), `analysis/
  oracle_intervention.py`, `analysis/image_intervention.py`,
  `evaluation/fact_prediction.py` (note), `scripts/prepare_mimic.py`,
  `scripts/run_motivation.py` (M3 label markers), `configs/paths.yaml`
  (`mimic_official_dir`)
* `tests/test_label_semantics.py` rewritten (the previous tests pinned the
  invalid `0.0 → NO` semantics).
