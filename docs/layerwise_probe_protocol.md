# Layer-wise probe protocol (task C, H2)

Status: IMPLEMENTED and unit-tested (`tests/test_layerwise_probe.py`, 15
tests). Real model: the layer-wise feature cache (`m3-layers`) ran as a smoke
on 2 studies per split with reports (204 arrays; §6) and the probe trainer ran
on that cache (correctly NOT_TRAINABLE: one class in two studies). No probe
result exists. The earlier 20-study smoke probe is NOT evidence for or against
H2: at that scale the probe only predicted the majority class (balanced
accuracy 0.5).

## 1. Stages

For one study, all from a FROZEN backbone, none containing reference text:

| stage | feature | question-specific |
|---|---|---|
| 1 vision encoder | vision-encoder output, mean over patches | no |
| 2 projector | projector output, mean over tokens | no |
| 3 LM image tokens | hidden state of the IMAGE tokens at 25 / 50 / 75 / 100 % of the depth (image-only prompt) | no |
| 4 LM question tokens | hidden state of the QUESTION tokens of observation k at the same depths | yes |
| 5 direct fact answer | whole-answer sequence probabilities of the model itself | yes |
| 6 report-derived facts | polarity the rule parser reads in a generated report (only when reports are generated) | yes |

Depth mapping (`layer_features.layer_index`): the hidden-state tuple index is
round-half-up of fraction × number of text layers. The real model has 34 text
layers (introspected, not assumed) → indices 9, 17, 26, 34; both number and
indices are recorded in every cache (`extractor.n_text_layers`,
`extractor.layer_indices`). Index 0 is the embedding output and is never
selected. The question-token span is LOCATED in the real token ids and must
occur exactly once (counting tokens of the pieces was off by one with the real
tokenizer; a mismatch raises instead of pooling the wrong positions).

## 2. Probes

* Primary instrument: a linear probe (logistic regression) on mean-pooled
  features. `max` pooling is the one controlled parameter-free alternative for
  pooling sensitivity. The MLP probe exists as a non-primary sensitivity
  analysis only.
* Labels only from supervision-eligible cells: 1 = positive, 0 = EXPLICIT
  negative; everything else is masked and dropped (`docs/fact_label_semantics_audit.md`).
* Fitting on the train split only; the regularisation C is chosen on the
  validation split only (grid 0.01 / 0.1 / 1 / 10 by balanced accuracy; the
  decision threshold is 0.5 unless `--tune-threshold` selects it on validation);
  the test split is scored once.
* Patient-level leakage: out-of-fold predictions on train use PATIENT-grouped
  folds; a feature cache stores `patient_ids`; the splits are patient-disjoint.
* The backbone stays frozen: feature extraction refuses a model with a
  trainable parameter and runs under `no_grad`; probes are fit on cached
  arrays.

## 3. Feature cache key

`features_<dataset>_layers_<sha1>.npz`, keyed by (`layer_features.cache_key`):
dataset, model checkpoint (base config hash + adapter hash), layer
specification, pooling method, preprocessing configuration (image size,
resampling, pan-and-scan, normalisation). Keys are `{feature}|{split}`;
question-specific features carry their own row ids because they exist only for
studies whose label for that observation is eligible.

## 4. Reports and controls (`models.probing`)

Per split: per-class AUROC (one value for a binary task), AUPRC, balanced
accuracy, macro-F1, recall by class, calibration (10-bin reliability table,
ECE, Brier) and the valid sample counts. **A metric whose class support is
missing is `null` and listed under `undefined`** — never 0 and never dropped.

Controls: the majority-class predictor, the class-prior predictor, a probe fit
on shuffled labels (what the pipeline scores without signal; mean / std over
permutations), patient-grouped out-of-fold train predictions, and — when the
cache holds them — the model's direct fact answer and the report-derived
statement (both with UNCERTAIN / not-stated treated as abstentions, counted,
never mapped to a class).

## 5. Candidate failure states (`analysis.failure_states`)

Three instruments per (study, observation): probe correct, model's own
decision correct, report states it correctly.

| probe | decision | report | candidate state |
|---|---|---|---|
| wrong | wrong | any | acquisition failure |
| right | wrong | any | utilization failure |
| right | right | wrong / omitted | expression failure |
| right | right | right | mastered |
| wrong | right | — | unknown (conflicting measurements: probe limit or shortcut) |
| any None | | | unknown (instrument missing) |
| unreliable label / probe | | | unknown (stated reason) |

Nothing is forced into a failure category: every non-matching case is `unknown`
with its reason counted. A soft assignment gives path strengths from the
instruments' confidences and flags an assignment as uncertain when no path
dominates. These are candidate mechanisms; M0's image interventions and task
G's fact injection are the experiments that can strengthen or refute them.

## 6. Reproduce

```bash
python scripts/run_motivation.py m3-layers --dataset mimic_cxr --limit 2 --reports
python scripts/train_probe.py --features <npz> --condition pleural_effusion \
    --feature lm_imageTokens@0.5
python scripts/train_probe.py --features <npz> --condition pleural_effusion \
    --feature "lm_questionTokens@1.0|pleural_effusion"
python scripts/train_probe.py --dataset mimic_cxr --layer projected     # legacy cache
```

A formal run needs a sample size fixed in advance; the smoke default (2
studies per split) only checks the paths.

## 6.1 What ran (2026-12-01)

Two caches, both on card 7, regenerated after the extraction scope became part
of the cache key (a 40-study extraction had overwritten a 2-study one):

| command | studies / split | contents | cache |
|---|---|---|---|
| `run_motivation.py m3-layers --limit 2 --reports` | 2 | 203 feature arrays: vision, projected, image tokens at 4 depths, 44 question-token arrays, 11 fact-answer vectors, 42 report-fact code vectors, generated reports | `features_mimic_cxr_layers_61d883ba545b.npz` |
| `run_motivation.py m3-layers --limit 40 --no-question-features` | 40 | 108 feature arrays (vision, projected, image tokens at 4 depths) + labels | `features_mimic_cxr_layers_26e252990c3d.npz` |

The hidden-state forward, the verified question span, the fact-answer
probabilities and the report-derived codes all produced finite output.

`scripts/train_probe.py` (CPU) on the 2-study cache returns `NOT_TRAINABLE:
the training rows hold one class` for all 14 observations (re-checked on
2026-12-02) and refuses an unknown feature key. On the 40-study cache it runs
the full path for pneumonia (7 / 7 / 7 eligible rows in train / val / test)
and edema (5 / 12 / 7) on four features (`vision`, `projected`,
`lm_imageTokens@0.5`, `lm_imageTokens@1.0`): regularisation chosen on
validation, the control block (majority class, class prior, 20-permutation
shuffled-label probe), calibration table, and — for edema, whose test rows
hold one class — `roc_auc`, `auprc`, `balanced_accuracy` and `macro_f1` as
`null` with the reason listed under `undefined`. Only 3 of the 14 observations
are trainable at this scale (consolidation was not probed); the direct fact
answer, the question-token stage and generated reports were not extracted at
this scope.

The exact numbers, the per-class support of all 14 observations and the
freshness checks are in `docs/layerwise_probe_40study_smoke_results.md`. They
are plumbing evidence with 5–12 eligible rows and are not a result. The first
40 test studies were scored once by these probes and used for nothing else.

## 7. Not done

* Any scientifically usable probe result on layer-wise features (the
  40-study run in §6.1 is plumbing; a cache with thousands of studies per
  split is a Phase 3 item — `docs/phase3_experiment_plan.md` §3.2).
* The pooling-sensitivity comparison on real data.
