# Layer-wise probes on the 40-study cache — exact results of the plumbing run

Evidence level: **L1 engineering smoke** (Phase 2). This report exists so that
the numbers of the 40-study probe run are on record with their sample sizes,
controls and undefined metrics. **Nothing here supports or refutes H2 or any
other hypothesis** (§7 lists why). Nothing here enters
`experiments/RESULTS.md`.

All times are UTC. Artifacts are under `<outputs_root>/probes/`.

## 1. The cache the probes read

| item | value |
|---|---|
| file | `features_mimic_cxr_layers_26e252990c3d.npz` (5,188,374 bytes) |
| cache key (sha1 of dataset, checkpoint, layers, pooling, preprocessing, observations, scope) | `26e252990c3d` |
| recorded scope | `{limit_per_split: 40, question_features: false, reports: false}` |
| created | 2026-12-01 16:03:23 (file mtime 16:03:24), card 7, log `logs/phase2/m3_layers_smoke40b.log` |
| studies | train 40 / val 40 / test 40; 0 missing images |
| patients | train 12 / val 19 / test 6; largest studies-per-patient 11 / 12 / 18 |
| split disjointness | 0 shared studies and 0 shared patients between any two splits |
| arrays | 108: `vision` (40 × 1152), `projected` (40 × 2560), `lm_imageTokens@{0.25, 0.5, 0.75, 1.0}` (40 × 2560), `y|<observation>` and `report_fact_<observation>` (14 each), `study_ids`, `patient_ids` — per split |
| depth mapping | `n_text_layers` 34 → layer index 9 / 17 / 26 / 34 for 25 / 50 / 75 / 100 % |
| pooling | mean |
| label markers | 1 = positive, 0 = explicit negative, −9 = masked (uncertain or blank) |
| checkpoint | frozen MedGemma 1.5 4B IT, `base_model_config_sha1 e7fd455ed9ac13bd`, no adapter |
| code state | `git_commit 30a6d1f-dirty`; the newest file under `factroute/`, `scripts/`, `tests/`, `configs/` is dated 16:00:37 on 2026-12-01, before this cache was written (16:03:24) |
| array sanity | all finite; no all-zero rows; no duplicate rows in any feature × split |

The second cache of this task, `features_mimic_cxr_layers_61d883ba545b.npz`
(2 studies per split, question features and generated reports, 203 arrays,
created 16:01:59), has a different key; its scopes differ only in
`limit_per_split`, `question_features` and `reports`. No probe is trainable on
it: `scripts/train_probe.py` returns `NOT_TRAINABLE: the training rows hold
one class` for all 14 observations (0 eligible training rows; the two training
studies belong to one patient). It holds no probe result.

## 2. Freshness checks performed on 2026-12-02

| check | result |
|---|---|
| keys of the two caches | differ: `61d883ba545b` vs `26e252990c3d`; only the `scope` field differs |
| keys recomputed with the current code (`layer_features.cache_key`) | `61d883ba545b` and `26e252990c3d` reproduced |
| the collision that motivated the scope field | without `scope` both extractions hash to `95347e24d8ff`, the id in the 15:34:45 log; that orphan cache is gone |
| extraction after the last code change | cache written 16:03:24; `factroute/models/layer_features.py` last modified 16:00:19 |
| probes after the cache | 8 probe files written 16:05:09 – 16:05:51; each names `features_file = features_mimic_cxr_layers_26e252990c3d.npz` and `cache_key.sha1 = 26e252990c3d` |
| re-fitting from the cache now | all 8 probes re-run with `scripts/train_probe.py --permutations 20` into a temporary directory: **0 differing fields** against the stored files (metrics, C tables, 20-permutation control, `git_commit`, config hashes) |
| cached labels vs the current label code | all 1,680 label markers (14 observations × 40 studies × 3 splits) and all study / patient ids identical to a fresh `load_manifest` + `labelled_cells` pass |

The 40-study extraction ran twice on 2026-12-01 (15:49:50 and 16:03:24, same
key). The probes postdate the second one.

## 3. Per-class support (label markers per split: positive / explicit negative / masked)

| observation | train | val | test | probe trainable (both classes in train) |
|---|---|---|---|---|
| enlarged_cardiomediastinum | 0 / 0 / 40 | 1 / 0 / 39 | 1 / 0 / 39 | no |
| cardiomegaly | 2 / 0 / 38 | 6 / 2 / 32 | 11 / 2 / 27 | no |
| lung_opacity | 5 / 0 / 35 | 6 / 0 / 34 | 21 / 3 / 16 | no |
| lung_lesion | 2 / 0 / 38 | 0 / 1 / 39 | 1 / 0 / 39 | no |
| edema | 2 / 3 / 35 | 10 / 2 / 28 | 7 / 0 / 33 | **yes** (probed) |
| consolidation | 1 / 2 / 37 | 1 / 4 / 35 | 2 / 0 / 38 | yes — NOT_RUN (3 training rows) |
| pneumonia | 3 / 4 / 33 | 4 / 3 / 33 | 6 / 1 / 33 | **yes** (probed) |
| atelectasis | 3 / 0 / 37 | 5 / 0 / 35 | 12 / 0 / 28 | no |
| pneumothorax | 1 / 0 / 39 | 0 / 4 / 36 | 1 / 4 / 35 | no |
| pleural_effusion | 4 / 0 / 36 | 15 / 4 / 21 | 6 / 3 / 31 | no |
| pleural_other | 0 / 0 / 40 | 0 / 0 / 40 | 0 / 0 / 40 | no |
| fracture | 0 / 0 / 40 | 1 / 0 / 39 | 1 / 0 / 39 | no |
| support_devices | 3 / 0 / 37 | 6 / 1 / 33 | 13 / 0 / 27 | no |
| no_finding | 22 / 0 / 18 | 12 / 0 / 28 | 4 / 0 / 36 | no (no explicit negative exists) |
| **all observations** | 48 / 9 / 503 | 67 / 21 / 472 | 86 / 13 / 461 | 2 probed, 1 not run, 11 not trainable |

Rows are studies × observations (560 per split). "Masked" = the official
labeler cell is blank or uncertain; such rows are dropped before fitting and
scoring.

## 4. Probes that were fitted (8 files, written 2026-12-01 16:05:09 – 16:05:51)

Linear probe (logistic regression), fitted on the eligible TRAIN rows, C
chosen on VAL balanced accuracy, threshold 0.5, TEST scored once. Eligible
rows — reported separately:

| observation | train | val | test | train class prior |
|---|---|---|---|---|
| pneumonia | 7 (3 pos / 4 neg) | 7 (4 / 3) | 7 (6 / 1) | 0.4286 |
| edema | 5 (2 pos / 3 neg) | 12 (10 / 2) | 7 (7 / 0) | 0.4000 |

### 4.1 Pneumonia — probe metrics

| feature | dim | C | val AUROC | val AUPRC | val bal-acc | val macro-F1 | val acc | val ECE | val Brier | val majority rate | test AUROC | test AUPRC | test bal-acc | test macro-F1 | test acc | test ECE | test Brier | test majority rate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `vision` | 1152 | 0.1 | 0.5000 | 0.7679 | 0.6250 | 0.5333 | 0.5714 | 0.1656 | 0.2595 | 0.5714 | 1.0000 | 1.0000 | 0.5833 | 0.2857 | 0.2857 | 0.4223 | 0.2810 | 0.8571 |
| `projected` | 2560 | 0.1 | 0.5000 | 0.7679 | 0.6250 | 0.5333 | 0.5714 | 0.1945 | 0.2530 | 0.5714 | 1.0000 | 1.0000 | 0.8333 | 0.6500 | 0.7143 | 0.4719 | 0.2427 | 0.8571 |
| `lm_imageTokens@0.5` | 2560 | 0.01 | 0.6667 | 0.7708 | 0.5833 | 0.5714 | 0.5714 | 0.4293 | 0.3174 | 0.5714 | 0.6667 | 0.9484 | 0.8333 | 0.6500 | 0.7143 | 0.2847 | 0.2559 | 0.8571 |
| `lm_imageTokens@1.0` | 2560 | 0.01 | 0.5833 | 0.7470 | 0.6250 | 0.5333 | 0.5714 | 0.3551 | 0.2643 | 0.5714 | 0.8333 | 0.9762 | 0.8333 | 0.6500 | 0.7143 | 0.3498 | 0.2203 | 0.8571 |
| `lm_imageTokens@0.25`, `@0.75` | — | — | NOT_RUN (features cached, no probe fitted) | | | | | | | | | | | | | | | |

Confusion matrices (rows = true 0 / 1, columns = predicted 0 / 1):
val — `vision`, `projected`, `lm@1.0`: [[3, 0], [3, 1]]; `lm@0.5`: [[2, 1], [2, 2]].
test — `vision`: [[1, 0], [5, 1]]; `projected`, `lm@0.5`, `lm@1.0`: [[1, 0], [2, 4]].

C selection on val (balanced accuracy / AUROC): `vision` 0.01: 0.5 / 0.5, 0.1:
0.625 / 0.5, 1: 0.625 / 0.6667, 10: 0.625 / 0.8333 → 0.1; `projected` 0.5 / 0.5,
0.625 / 0.5, 0.625 / 0.75, 0.625 / 0.8333 → 0.1; `lm@0.5` 0.5833 / 0.6667,
0.4583 / 0.6667, 0.4583 / 0.6667, 0.4583 / 0.6667 → 0.01; `lm@1.0` 0.625 /
0.5833, 0.625 / 0.5833, 0.625 / 0.5833, 0.4583 / 0.5833 → 0.01.

### 4.2 Edema — probe metrics

| feature | dim | C | val AUROC | val AUPRC | val bal-acc | val macro-F1 | val acc | val ECE | val Brier | val majority rate | test AUROC | test AUPRC | test bal-acc | test macro-F1 | test acc | test ECE | test Brier | test majority rate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `vision` | 1152 | 10 | 1.0000 | 1.0000 | 0.9000 | 0.7778 | 0.8333 | 0.3304 | 0.1513 | 0.8333 | undefined | undefined | undefined | undefined | 0.8571 | 0.2866 | 0.1062 | 1.0000 |
| `projected` | 2560 | 10 | 1.0000 | 1.0000 | 0.9000 | 0.7778 | 0.8333 | 0.2758 | 0.1535 | 0.8333 | undefined | undefined | undefined | undefined | 0.8571 | 0.2489 | 0.0973 | 1.0000 |
| `lm_imageTokens@0.5` | 2560 | 0.01 | 0.9500 | 0.9909 | 0.9500 | 0.8737 | 0.9167 | 0.1243 | 0.0823 | 0.8333 | undefined | undefined | undefined | undefined | 1.0000 | 0.0050 | 0.0001 | 1.0000 |
| `lm_imageTokens@1.0` | 2560 | 0.01 | 0.9500 | 0.9909 | 0.9500 | 0.8737 | 0.9167 | 0.3138 | 0.1527 | 0.8333 | undefined | undefined | undefined | undefined | 1.0000 | 0.3902 | 0.1560 | 1.0000 |
| `lm_imageTokens@0.25`, `@0.75` | — | — | NOT_RUN (features cached, no probe fitted) | | | | | | | | | | | | | | | |

Confusion matrices: val — `vision`, `projected`: [[2, 0], [2, 8]]; `lm@0.5`,
`lm@1.0`: [[2, 0], [1, 9]]. test — `vision`, `projected`: [[0, 0], [1, 6]];
`lm@0.5`, `lm@1.0`: [[0, 0], [0, 7]] (no negative row exists in test).

C selection on val: `vision` 0.5 / 0.95, 0.5 / 0.95, 0.85 / 1.0, 0.9 / 1.0 →
10; `projected` 0.5 / 0.95, 0.8 / 1.0, 0.85 / 1.0, 0.9 / 1.0 → 10; `lm@0.5` and
`lm@1.0`: all four values of C give 0.95 / 0.95 — the grid cannot separate
them and the smallest (0.01) is kept by the rule.

### 4.3 Controls (identical for the four features of one observation)

| observation | split | majority class (from train) | class-prior predictor | shuffled-label probe (20 permutations, scored on test) | train out-of-fold (patient-grouped) |
|---|---|---|---|---|---|
| pneumonia | val | class 0: acc 0.4286, bal-acc 0.5, macro-F1 0.3 | 0.4286: AUPRC 0.5714, bal-acc 0.5, acc 0.4286, ECE 0.1429, Brier 0.2653; AUROC undefined (constant score) | — | — |
| pneumonia | test | class 0: acc 0.1429, bal-acc 0.5, macro-F1 0.125 | AUPRC 0.8571, bal-acc 0.5, acc 0.1429, ECE 0.4286, Brier 0.3061; AUROC undefined (constant score) | `vision` bal-acc 0.4625 ± 0.1635, AUROC 0.4833 ± 0.4180; `projected` 0.4917 ± 0.2414, 0.4833 ± 0.3833; `lm@0.5` 0.4792 ± 0.2498, 0.4667 ± 0.3559; `lm@1.0` 0.5750 ± 0.1622, 0.4750 ± 0.2701 | n 7: `vision`, `projected`, `lm@1.0` acc 0.2857, bal-acc 0.25, macro-F1 0.2222; `lm@0.5` acc 0.5714, bal-acc 0.5833, macro-F1 0.5714 |
| edema | val | class 0: acc 0.1667, bal-acc 0.5, macro-F1 0.1429 | 0.4: AUPRC 0.8333, bal-acc 0.5, acc 0.1667, ECE 0.4333, Brier 0.3267; AUROC undefined (constant score) | — | — |
| edema | test | class 0: acc 0.0; bal-acc and macro-F1 undefined (single class) | AUPRC, bal-acc, macro-F1 undefined; acc 0.0, ECE 0.6, Brier 0.36 | **undefined** for all four features: the test rows hold one class, so balanced accuracy and AUROC of every permutation are undefined | n 5: acc 0.6, bal-acc 0.5, macro-F1 0.375 (all four features) |

### 4.4 Explicitly undefined metrics (stored as `null` with the reason under `undefined`)

| where | metrics | recorded reason |
|---|---|---|
| edema, test, every predictor | AUROC, AUPRC, balanced accuracy, macro-F1, recall by class | "only class 1 present" |
| class-prior predictor, val and test | AUROC | "constant score" |
| edema, test, majority class | balanced accuracy, macro-F1 | "single class" |
| edema, shuffled-label probe (4 files) | balanced accuracy, AUROC | all permutations undefined on a single-class test split |
| report-derived statement, val and test (8 files) | all metrics; `n_evaluated` 0, abstention rate 1.0 | "all metrics: no eligible row" — no report was generated in this scope (`report_fact_*` are −9 in all 1,680 cells) |

### 4.5 Instruments absent at this scope

* **Direct fact answer** (`factqa|*`): not extracted (`question_features:
  false`) → the comparison `direct_fact_qa` is absent from the 8 files.
* **Question-token stage** (`lm_questionTokens@*`): not extracted at 40-study
  scale; it exists only in the 2-study cache, where nothing is trainable.
* **Report-derived statements**: no reports were generated; the instrument
  abstains on every row.
* `lm_imageTokens@0.25` and `@0.75`: features cached, probes NOT_RUN.
* consolidation: trainable in principle (1 positive / 2 explicit negative
  training rows), NOT_RUN.

## 5. Split usage

`run_motivation.py m3-layers` extracts the same number of studies from
train, val AND test. The model's contact with the **test** split in this task
was therefore exactly this: the 2-study extraction (`--limit 2 --reports`)
generated and parsed a report for each of the first 2 test studies; the
40-study extraction read the first 40 test studies (features and labels), and
the 8 plumbing probes scored those 40 rows once. No test number was used to
choose anything — C was chosen on val and no decision rests on these values.
Data-level processing of the test split (manifest preparation, label
statistics, the study-by-study check against the official split file) is not
model use. Before this audit `docs/phase2_smoke_test_report.md` said the test
split was "never used"; that statement is corrected there.

## 6. What the numbers are

Plumbing evidence that the path works end to end on the real model: features
are finite and distinct, labels are masked as intended, C is selected on val,
the control block is produced, metrics without class support come out as
`null` with a reason instead of a number, and the whole run is reproducible
from the cache (§2).

## 7. Why no conclusion may be drawn

1. **5 or 7 training rows against 1,152–2,560 features.** A logistic
   regression fitted on 5–7 points cannot be read as "decodability"; its
   weight vector is determined by those rows.
2. **Edema has no negative test row.** Every discrimination metric on test is
   undefined; the test accuracy of 1.0 equals the majority rate of 1.0.
3. **Pneumonia's test AUROC of 1.0 rests on 6 positive–negative pairs** (6
   positive, 1 negative). Under a random ranking the probability of that
   value is 1/7 = 0.143. The same probe (`vision`) has test accuracy 0.2857,
   below the majority rate 0.8571, at the fixed threshold 0.5.
4. **The shuffled-label control cannot be evaluated for edema** (single-class
   test), and for pneumonia its AUROC spread over 20 permutations is ± 0.27 to
   ± 0.42 at 7 rows.
5. **Rows are not independent.** The 40 studies of a split come from 12 / 19 /
   6 patients; one test patient contributes 18 of the 40 test studies.
6. **C cannot be separated for edema** (four values tie), and val balanced
   accuracy is computed from 20 (edema) or 12 (pneumonia) positive–negative
   pairs.
7. **Labels are labeler-derived** (official CheXpert table), not image truth;
   the labeler's negation precision is itself unaudited.
8. **Two of the three planned instruments are missing** at this scope (direct
   fact answer, report-derived statements), so no "probe vs. readout"
   comparison exists.
9. The scientific status of M3 therefore stays **NOT_TESTED (H2 open)**.

## 8. Reproduce (CPU; writes into a temporary directory, the stored files are not touched)

```bash
C=<outputs_root>/probes/features_mimic_cxr_layers_26e252990c3d.npz
for cond in pneumonia edema; do for feat in vision projected "lm_imageTokens@0.5" "lm_imageTokens@1.0"; do
  CUDA_VISIBLE_DEVICES="" python scripts/train_probe.py --features "$C" --dataset mimic_cxr \
      --condition "$cond" --feature "$feat" --permutations 20 --out /tmp/probe_refit
done; done
python scripts/run_motivation.py m3-layers --dataset mimic_cxr --limit 40 --no-question-features   # GPU; regenerates the cache
```

Executed on 2026-12-02: the refit reproduced all 8 files with 0 differing
fields; the cache regeneration was NOT repeated (no GPU work in this audit).
