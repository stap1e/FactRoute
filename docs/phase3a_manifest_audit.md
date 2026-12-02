# Phase 3A manifest audit — the pilot training population and its companions (PILOT_ONLY)

All subsets were built on 2026-12-02 from the official MIMIC-CXR splits of the
processed manifest, with `scripts/build_subset_manifest.py` (code `674569a`,
tree clean). No new split was created, no validation or test quantity entered
a training subset, and the test split was not read. The selection rule was
fixed before any subset was built; every audit below compares the subset with
its own sampling population. Artifacts:
`<outputs_root>/phase3a/manifests/`.

## 1. Selection rule

* Unit = **patient**: every eligible study of a selected patient is in the
  subset or none is. No patient is split between a subset and its complement.
* Order = `sha256("2026:<patient_id>")` ascending — a pure function of the
  seed, independent of the manifest order (the first 40 MIMIC studies of each
  split come from 1–2 patients) and of Python's hash randomisation.
* Patients are taken in that order while they fit the target; a residual is
  filled with whole patients from the rest of the order (fewest patients).
* Eligible = non-empty findings text and every listed image file exists. No
  study of the train or val split failed this rule.
* A manifest is a canonical JSONL file (rank, study_id, patient_id, split,
  n_images, views, findings_words) plus a sidecar carrying its SHA-256, the
  split manifest's SHA-256, the algorithm, the code state and the audit.
  `--audit-only` re-runs the selection and refuses unless it reproduces the
  frozen file byte for byte.

## 2. The manifests

| manifest | split | studies | patients | SHA-256 |
|---|---|---|---|---|
| pilot training `pilot_train_20k_seed2026` | train | **20,000** | **8,094** | `7cc29c0065b9a1f7393d64a0e30a9831a4524990ea1fb160fdbce8d0f943cda1` |
| validation monitoring `val_monitor_500_seed2026` | val | 500 | 201 | `07395c24eb37b302362108c15367c1eb6ebb0b9aa11a4ac157027c168a00c113` |
| M3 feature subset (train) `m3_train_1500_from_pilot_seed2026` | train, inside the pilot | 1,500 | 583 | `28168bf221e6c53f348d6fc0858017f96d1ba4e77c40e273b46e48421957d0d4` |
| M3 feature subset (val) = the validation monitoring manifest | val | 500 | 201 | `07395c24…` |

Parent split manifests (processed): `train.jsonl` sha256
`5c724206f64be564e3840244a69a9c97a3e3cd61f5d0f1afbd80fae72ae3cb45`
(145,471 studies, 58,595 patients); `val.jsonl` sha256
`d411a721e05e8a631a5a591c60f62426953b47a1d4082ef9a35982e70a3b91e0`
(1,151 studies, 448 patients). Patients of the pilot and of the val subset
are disjoint by the official split (0 shared).

The pilot holds 8,093 patients taken in seeded order (19,971 studies) plus
one whole patient with 29 studies for the residual. The pilot's 8,094
patients are **13.8 % of the training patients** and its 20,000 studies
**13.8 % of the training studies**; it is the common reference training
population for future Stage-B comparisons.

## 3. Pilot vs the full official training split

| statistic | full train (145,471) | pilot (20,000) | pilot 95 % interval* | full inside? |
|---|---|---|---|---|
| studies per patient | 2.483 (max 102; 33,721 single-study patients) | 2.471 (max 52; 4,689 single-study patients) | [2.406, 2.545] | yes |
| AP / PA studies | 75,662 / 69,809 (PA 47.99 %) | 10,410 / 9,590 (PA 47.95 %) | PA share [46.7 %, 49.4 %] | yes |
| findings words, mean | 48.98 | 49.00 | [48.60, 49.47] | yes |
| findings words, p5 / median / p95 | 20 / 45 / 90 | 20 / 45 / 90 | — | — |
| definite (eligible) label cells per study | 1.942 | 1.932 | [1.904, 1.962] | yes |
| studies with ≥ 1 explicit negative | 25.7 % | 25.2 % (5,033) | — | — |
| positive cells | 223,627 (11.0 %) | 30,714 (10.97 %) | — | — |
| explicit-negative cells | 58,925 (2.9 %) | 7,919 (2.83 %) | — | — |
| uncertain cells | 40,652 (2.0 %) | 5,619 (2.01 %) | — | — |
| unknown (blank) cells | 1,713,390 (86.1 %) | 235,748 (84.2 %) | — | — |

\* patient-cluster bootstrap of the pilot statistic (200 draws, seed 2026).
Over the 32 compared statistics (14 positive shares, 14 explicit-negative
shares, studies per patient, PA share, mean words, eligible cells per study)
the largest absolute deviation is 0.025 words of mean length; **the full value
lies outside the pilot interval for 0 of 32**.

### Per observation (pilot n = 20,000 studies; full n = 145,471)

| observation | positive | explicit negative | uncertain | unknown |
|---|---|---|---|---|
| atelectasis | 3,105 (15.53 %) / 15.41 % | 66 (0.33 %) / 0.34 % | 917 (4.58 %) / 4.56 % | 15,912 |
| cardiomegaly | 2,403 (12.02 %) / 12.34 % | 532 (2.66 %) / 2.53 % | 197 (0.98 %) / 0.95 % | 16,868 |
| consolidation | 494 (2.47 %) / 2.39 % | 730 (3.65 %) / 3.79 % | 377 (1.88 %) / 1.80 % | 18,399 |
| edema | 1,930 (9.65 %) / 9.21 % | 1,199 (6.00 %) / 6.24 % | 1,026 (5.13 %) / 5.19 % | 15,845 |
| enlarged_cardiomediastinum | 347 (1.74 %) / 1.87 % | 229 (1.15 %) / 1.17 % | 267 (1.33 %) / 1.32 % | 19,157 |
| fracture | 329 (1.65 %) / 1.75 % | 100 (0.50 %) / 0.46 % | 63 (0.32 %) / 0.31 % | 19,508 |
| lung_lesion | 491 (2.46 %) / 2.47 % | 55 (0.27 %) / 0.33 % | 96 (0.48 %) / 0.47 % | 19,358 |
| lung_opacity | 4,031 (20.16 %) / 20.30 % | 234 (1.17 %) / 1.23 % | 320 (1.60 %) / 1.61 % | 15,415 |
| no_finding | 8,645 (43.23 %) / 43.02 % | 0 / 0 | 0 / 0 | 11,355 |
| pleural_effusion | 3,144 (15.72 %) / 16.52 % | 1,116 (5.58 %) / 5.68 % | 511 (2.56 %) / 2.39 % | 15,229 |
| pleural_other | 117 (0.58 %) / 0.65 % | 8 (0.04 %) / 0.04 % | 49 (0.24 %) / 0.29 % | 19,826 |
| pneumonia | 1,341 (6.71 %) / 6.49 % | 1,632 (8.16 %) / 8.31 % | 1,707 (8.54 %) / 8.60 % | 15,320 |
| pneumothorax | 666 (3.33 %) / 3.33 % | 1,827 (9.13 %) / 9.33 % | 63 (0.32 %) / 0.35 % | 17,444 |
| support_devices | 3,671 (18.36 %) / 18.00 % | 191 (0.95 %) / 1.05 % | 26 (0.13 %) / 0.09 % | 16,112 |

Format: pilot count (share) / full-train share. Each cell is one study ×
observation (280,000 in the pilot). `no_finding` has no explicit negatives
anywhere (the labeler never negates it in the official table). Label
eligibility follows `factroute.data.label_semantics`: a stored `0.0` without
an explicit source is unknown, never a negative.

**Label eligibility for supervision in the pilot:** 38,633 definite cells
(positive or explicit negative) in 19,310 studies; 7,919 of them explicit
negatives in 5,033 studies — the fact-QA stream of a Stage-B arm on this
population would hold YES / NO / UNCERTAIN targets in the ratio
30,714 : 7,919 : 5,619 before class balancing.

### Disease co-occurrence (positive × positive)

P(positive on b | positive on a) over the 182 ordered pairs whose given
observation has ≥ 1,000 positives in the full split: the largest absolute
deviation of the pilot from the full split is **0.061** (pneumothorax →
pleural effusion: 0.216 vs 0.277), then 0.052 (edema → pleural effusion:
0.373 vs 0.425) and 0.051 (enlarged cardiomediastinum → edema: 0.205 vs
0.154). Among the 14 pairs with a rarer given observation (< 1,000 positives)
the largest deviation is 0.075 (pleural_other → pleural_effusion, 117 pilot
cases). 5 ordered pairs in total deviate by more than 0.05 — two with a rare
given observation and three whose given observation has 2,720 to 13,391
positives in the full split — where a 20,000-study sample is expected to
move a conditional probability by a few hundredths. The full 14 × 14 count
matrices are in `pilot_train_20k_seed2026.audit.json`.

## 4. Validation monitoring subset (500 studies, 201 patients)

| statistic | full val (1,151 / 448 patients) | subset (500 / 201) | subset 95 % interval |
|---|---|---|---|
| studies per patient | 2.569 | 2.488 (max 28; 118 single-study patients) | [2.040, 2.995] |
| PA share | 47.2 % | 48.4 % | [41.7 %, 56.1 %] |
| findings words, mean | 48.81 | 48.73 | [46.07, 51.40] |
| definite cells per study | 1.910 | 1.906 | [1.774, 2.039] |
| definite facts | 2,198 (1,751 positive, 447 explicit negative) | 953 (743 / 210) | — |

The full value lies outside the subset interval for 0 of 32 statistics; the
largest deviation is 0.08 studies per patient. With 500 studies the
conditional co-occurrence proportions of rare observations are noisy (36
pairs deviate by more than 0.05, all with small denominators) — the subset is
for monitoring fixed facts along training, not for co-occurrence estimates.

## 5. M3 feature subset (train: 1,500 studies from the pilot population)

1,500 studies of 583 patients (seeded whole-patient draw restricted to the
pilot manifest); definite cells 2,969 (1,464 studies with ≥ 1). Against the
pilot population: studies per patient 2.573 vs 2.471 (interval [2.32, 2.86]),
PA share 47.8 % vs 48.0 % ([44.0 %, 53.0 %]), mean words 50.56 vs 49.00
([48.31, 52.39]), definite cells per study 1.979 vs 1.932 ([1.87, 2.08]); the
population value lies inside the interval for all 32 statistics.
Per-observation support (positive / explicit negative):
atelectasis 243/10, cardiomegaly 172/41, consolidation 26/64, edema 179/88,
enlarged_cardiomediastinum 27/20, fracture 33/6, lung_lesion 30/4,
lung_opacity 284/22, no_finding 644/0, pleural_effusion 228/91,
pleural_other 12/1, pneumonia 108/115, pneumothorax 77/153, support_devices
276/15. With the validation side (500 studies) the preregistered support rule
(≥ 30 / 30 in train, ≥ 10 / 10 in val) admits cardiomegaly, edema,
pleural_effusion, pneumonia and pneumothorax.

## 6. Deviations from the full population, stated

* The pilot covers 13.8 % of the training studies and 13.8 % of the training
  patients; it is a sample, and absolute training behaviour on 20,000 studies
  is not the full-data behaviour.
* Whole-patient selection keeps the patient-size distribution of the
  population (2.47 vs 2.48 studies per patient) but gives fewer distinct
  patients than a study-level draw would (≈ 8,100 instead of ≈ 15,100).
* Explicit negatives stay scarce (2.8 % of cells); per-observation
  positive shares deviate by at most 0.8 percentage points
  (pleural_effusion 15.7 % vs 16.5 %), inside the sampling interval.
* Conditional co-occurrence of rare observations deviates by up to 0.075.
* No stratification by view, finding or length was applied; with 20,000
  studies the simple seeded draw was already within noise on every compared
  marginal.
