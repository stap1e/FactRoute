# Phase 3A visual learning dynamics — B0 instrument calibration and the B1 pilot along one epoch (Tasks D, F, G) (PILOT_ONLY)

Status: **PILOT_OBSERVED** for everything measured here — one training run,
one seed, 13.8 % of the training split, official **validation** split only
(test split never read). Every reference is derived from the radiology
**report** (CheXpert labeler table and CheXbert on the reference report):
the numbers are agreement with report-derived labels, **not** independently
established image truth. Nothing here is evidence for or against H0–H6.

Sources: `<outputs_root>/phase3a/metrics/dynamics.json` (written by
`scripts/phase3a_analyze.py dynamics` at commit `b20e30a` from the cached
evaluation records; patient-clustered bootstrap, 2,000 draws, seed 2026,
95 % percentile intervals), evaluation runs under
`<outputs_root>/phase3a/eval/<label>/` (result cache under
`<outputs_root>/cache/phase3a/`), figures under
`<outputs_root>/phase3a/figures/`. An earlier execution at `6ea1a95` wrote
the per-checkpoint blocks of the last checkpoint only (a regression introduced
with the post-hoc concentration block, fixed in `9abf946` with a regression
test); it is superseded and no number here comes from it. The complete
runs at `73be2af`, `9abf946`, `d458cc3` and `70be143` reproduce every number of
this run except the blocks that did not exist yet (checked by comparing the
JSON files).

Code revisions of the evaluation runs (end-of-run labels; all clean; the
revisions differ only in analysis scripts, tests, docs and helpers the
evaluation path does not call): B0 `a76125a` (scoring, report loss and
generation computed at `70ebb78` and read from the cache, see §2), steps 313
and 625 `a76125a`, steps 938 and 1,250 and both same-batch generation runs
`2fba5a9`.

## 1. Populations and what each number means

| population | studies | definite facts (YES / NO) | patients | used for |
|---|---|---|---|---|
| endpoint (full validation, label-bearing studies) | 1,131 of 1,151 | 2,198 (1,751 / 447) | 433 | checkpoints 0 % and 100 %: fact QA, controls, matched pairs, report generation, CheXbert |
| monitoring subset (frozen manifest `val_monitor_500_seed2026`) | 492 of 500 | 953 (748 / 205) | 194 | every checkpoint 0 / 25 / 50 / 75 / 100 %: the same quantities on the same facts |

* A **definite fact** = one study × observation whose reference is YES
  (positive mention) or NO (explicit negated mention from the official
  CheXpert table). A stored zero without an explicit source is unknown and
  never read as a negative.
* **UNCERTAIN-referenced facts** (321 on the endpoint population, 139
  patients) are kept apart and reported separately (§2.7).
* Three levels are distinguished throughout: (a) *report-derived correctness*
  — the model's answer or generated report agrees with the report-derived
  reference (measured); (b) *evidence availability* — whether the visual
  representation contains the information (probe on the projected image
  representation; `docs/phase3a_layerwise_probe_report.md`); (c)
  *independently established image truth* — **NOT_MEASURED** in Phase 3A
  (no external labelled source on the host; see
  `docs/phase3a_independent_visual_evaluation_plan.md`).

## 2. B0 — instrument calibration of the pretrained model (0 %)

Evaluation of the pretrained model without adapter (`step0000`). Scoring,
report loss and generation were computed at commit `70ebb78`; the CheXbert
labels at `a76125a` after the labeler fix (preregistration addendum A1); the
label-batch check on these very reports found 0 differing statuses of
15,834 × 14 cells between one whole-set batch and chunks of 8–128.

### 2.1 Report generation (1,131 studies; agreement with the reference report)

| quantity | B0 |
|---|---|
| length | 57.0 words per report vs 48.8 in the reference (ratio 1.17); abstention 0 % |
| NLG | BLEU-4 0.090, METEOR 0.156, ROUGE-L 0.258, CIDEr 0.141 |
| CheXbert vs CheXbert(reference), positive class, 5 main observations | macro F1 **0.345** (precision 0.319, recall 0.396), micro F1 **0.539** (0.501 / 0.585) |
| per observation (F1) | cardiomegaly 0.529, consolidation **0.000**, edema 0.465, enlarged cardiomediastinum **0.050**, pleural effusion 0.681 |
| rule-parsed statements (unaudited parser) | condition F1 0.660, positive F1 0.501, positive omission 0.458, unsupported positive 0.534, contradicted positive 0.082 |
| rule-based hallucination taxonomy, per report | false-positive finding 0.061, incorrectly negated finding 0.076, unsupported historical comparison 0.295, unsupported clinical-history claim 0.073, clinically relevant omission 0.972 |
| not measurable | anatomical location, laterality, severity, diagnostic certainty (no annotation source); 4,955 of 7,207 generated statements are unverifiable against the reference |
| teacher-forced report loss | 2.738 per instance (token-weighted 2.665 over 84,737 supervised tokens) |

Reading: the pretrained model writes longer reports than the reference and
its statements agree poorly with the reference's CheXbert labels; the
rule-based omission / unsupported rates are descriptive only (the parser is
unaudited). These are report-agreement instruments; they cannot say whether
a statement that disagrees with the reference is wrong on the image.

### 2.2 Direct fact QA with the correct image (2,198 definite facts, 433 patients)

Accuracy **0.848** [0.833, 0.864]; positive recall 0.842 [0.823, 0.859];
explicit-negative recall 0.875 [0.847, 0.902]; always-YES baseline 0.797.

| observation | n | YES / NO | acc | always-YES | YES recall | NO recall | AUROC of p(YES) | mean p(YES) YES / NO |
|---|---|---|---|---|---|---|---|---|
| atelectasis | 174 | 172 / 2 | 0.983 | 0.989 | 0.994 | 0.000 | 0.767 (2 negatives) | 0.992 / 0.998 |
| cardiomegaly | 176 | 144 / 32 | 0.778 | 0.818 | 0.819 | 0.594 | 0.823 | 0.830 / 0.438 |
| consolidation | 70 | 28 / 42 | 0.843 | 0.600 | 0.714 | 0.929 | 0.937 | 0.717 / 0.081 |
| edema | 198 | 127 / 71 | 0.717 | 0.641 | 0.567 | 0.986 | 0.887 | 0.569 / 0.023 |
| enlarged_cardiomediastinum | 34 | 18 / 16 | 0.706 | 0.529 | 0.778 | 0.625 | 0.819 | 0.775 / 0.363 |
| fracture | 17 | 12 / 5 | 0.235 | 0.706 | 0.000 | 0.800 | 0.517 | 0.018 / 0.190 |
| lung_lesion | 37 | 33 / 4 | 0.351 | 0.892 | 0.273 | 1.000 | 0.765 | 0.280 / 0.012 |
| lung_opacity | 209 | 201 / 8 | 0.904 | 0.962 | 0.920 | 0.500 | 0.864 | 0.915 / 0.498 |
| no_finding | 497 | 497 / 0 | 0.938 | 1.000 | 0.938 | — | undefined (single class) | 0.933 / — |
| pleural_effusion | 270 | 207 / 63 | 0.863 | 0.767 | 0.865 | 0.857 | 0.939 | 0.862 / 0.149 |
| pleural_other | 3 | 3 / 0 | 0.000 | 1.000 | 0.000 | — | undefined (single class) | 0.014 / — |
| pneumonia | 158 | 76 / 82 | 0.703 | 0.519 | 0.461 | 0.927 | 0.771 | 0.454 / 0.078 |
| pneumothorax | 143 | 32 / 111 | 0.811 | 0.776 | 0.281 | 0.964 | 0.729 | 0.271 / 0.040 |
| support_devices | 212 | 201 / 11 | 0.943 | 0.948 | 0.975 | 0.364 | 0.684 | 0.974 / 0.650 |

Reading: the overall accuracy hides very different behaviours. For
consolidation, edema and pneumonia the model answers NO almost always (NO
recall 0.93–0.99, YES recall 0.46–0.71); for atelectasis, no_finding and
support_devices it answers YES almost always; for pneumothorax (YES recall
0.28), lung_lesion (0.27) and fracture (0.00 of 12) it denies findings that
the report states. The AUROC of the raw p(YES) is high for several
observations (pleural effusion 0.94, consolidation 0.94, edema 0.89) even
where the argmax answer is poor: the score separates the classes, the
three-way decision does not.

### 2.3 Real versus control images

Accuracy on the same definite facts and the decomposition
A_t = mean log-softmax p(reference answer | image), B_t = the same under the
control, V_t = A_t − B_t (nats; patient-clustered 95 % intervals):

| condition | accuracy | YES recall | NO recall | A_t / B_t | V_t (micro) | V_t (macro over 14 observations) |
|---|---|---|---|---|---|---|
| correct image | 0.848 [0.833, 0.864] | 0.842 | 0.875 | A = −0.725 [−0.809, −0.643] | — | — |
| no image | 0.517 [0.479, 0.560] | 0.399 | 0.982 | B = −1.746 | **1.022** [0.872, 1.155] | 0.870 [−0.704, 2.996] |
| constant (black) image | 0.595 [0.562, 0.632] | 0.497 | 0.978 | B = −1.652 | **0.927** [0.763, 1.078] | 0.646 [−1.158, 2.967] |
| fixed random image | 0.603 [0.578, 0.630] | 0.559 | 0.776 | B = −2.209 | **1.484** [1.293, 1.672] | 1.403 [−0.106, 3.595] |

By reference class, V_t is positive for YES-referenced facts (no image 1.426
[1.252, 1.588]; constant 1.288; random 1.654) and **negative for the
explicit-negative facts under the no-image and constant controls** (−0.565
[−0.732, −0.412] and −0.487 [−0.658, −0.330]; random +0.821 [0.498, 1.190]).
Without an image the model says NO by default, which happens to be the right
answer for every explicit negative; the correct image lowers the likelihood
of that answer. The control conditions therefore do not measure one thing
for positives and negatives, and V_t is reported per stratum throughout.

Per observation (no-image control): support_devices 3.57, pleural effusion
1.81, edema 1.77, cardiomegaly 1.61, atelectasis 1.22, consolidation 1.11,
pneumonia 0.49 [−0.01, 0.97], lung_opacity 0.07, no_finding 0.07,
enlarged_cardiomediastinum 0.73 [−0.11, 1.40], lung_lesion −0.36, pneumothorax
−0.35 [−0.65, −0.04], fracture −0.86 [−1.34, −0.27] (n = 17), pleural_other
+1.30 (n = 3). For no_finding and lung_opacity the answer does not depend on
the image at all.

### 2.4 Matched opposite pairs (323 pairs, 211 patients)

Pairs are label-matched on the non-target observations; the image of one
study is replaced by the image of a study with the opposite target label.

| quantity | B0 |
|---|---|
| S = mean p(YES \| positive image) − p(YES \| negative image) | 0.427, patient-component-clustered 95 % interval [0.214, 0.614] (12 connected components); pair-level descriptive interval [0.370, 0.481] |
| D = mean log p_norm(YES \| pos) − log p_norm(YES \| neg) | 3.30 [2.02, 5.05] |
| pairwise discrimination (D > 0) | 0.817 of 323 pairs |
| accuracy on the target fact under the opposite image (646 target records, run summary) | 0.282 (YES recall 0.161, NO recall 0.403) |
| S per observation (pairs) | pleural effusion 0.675 (63), consolidation 0.591 (25), edema 0.493 (57), enlarged cardiomediastinum 0.439 (13), cardiomegaly 0.371 (32), pneumonia 0.330 (71), support_devices 0.294 (11), pneumothorax 0.237 (32), lung_opacity 0.196 (8), fracture −0.155 (5), lung_lesion −0.008 (4), atelectasis 0.000 (2) |

The 323 pairs are chained through shared patients into only 12 connected
components, so the clustered interval is coarse; the pair-level interval
ignores that dependence and is reported as a descriptive supplement only.
These are observational matches, not causal counterfactuals.

### 2.5 Non-target disturbance

Mean absolute change of p(YES) on the **non-target** observations of a study
when its image is replaced: no image 0.460 [0.430, 0.489]; constant image
0.350 [0.318, 0.380]; random image 0.159 [0.125, 0.195]; matched opposite
image 0.189 (clustered interval degenerate: [0.000, 0.191]). Swapping in a
label-matched opposite image moves the non-target answers much less than
no-image or constant-image controls (0.189 vs 0.460 / 0.350), but slightly
more than a random image (0.189 vs 0.159) — far from zero.

### 2.6 Calibration and uncertainty

| quantity | B0 |
|---|---|
| mean confidence (max candidate probability) | 0.976 at accuracy 0.848 → confidence ECE 0.130 |
| accuracy at confidence ≥ 0.5 / 0.9 / 0.99 | 0.848 (99.8 % of facts) / 0.876 (92.7 %) / 0.911 (82.4 %) |
| UNCERTAIN answers on definite facts | 0 of 2,198 |

The pretrained model is over-confident and never uses the uncertainty option;
its confidence carries little information about correctness (accuracy rises
only from 0.85 to 0.91 between ≥ 0.5 and ≥ 0.99).

### 2.7 UNCERTAIN-referenced facts (kept apart)

321 facts (139 patients) whose reference is an uncertain mention: with the
correct image the model answers YES 181 / NO 140 and UNCERTAIN 0 times; mean
p(UNCERTAIN) = 6 × 10⁻⁵ (no image 3 × 10⁻⁴, constant 2 × 10⁻⁴, random
4 × 10⁻⁵). The instrument cannot express "uncertain" at t = 0; any
uncertainty-aware failure typing is therefore unavailable at this
checkpoint.

### 2.8 Instrument verdicts used later

| instrument | status at t = 0 | consequence |
|---|---|---|
| fact QA, correct image | reliable as *report agreement* (tight intervals, 2,198 facts); NOT image truth | primary outcome of the pilot |
| no-image / constant / random controls | reliable; V_t differs in sign between YES- and NO-referenced facts | report per stratum; micro V_t alone is misleading |
| matched pairs | usable descriptively; 12 clusters | clustered intervals coarse; pair-level interval labelled descriptive |
| non-target disturbance | reliable for no / constant / random; matched-opposite interval degenerate | descriptive |
| report generation + CheXbert | reliable as *report agreement*; labeler batch-invariant on these reports | endpoint and monitoring report metric |
| rule parser, hallucination taxonomy | unaudited | descriptive only; never the sole basis of a failure type |
| calibration / uncertainty | confidence uncalibrated, UNCERTAIN never chosen | no uncertainty-aware typing at t = 0 |
| independent image truth | NOT_MEASURED (no source on the host) | every "correct" above means "agrees with the report" |

## 3. Dynamics along the epoch (monitoring population)

Every checkpoint is scored on the **same** 953 definite facts (748 YES / 205
NO; 194 patients; 492 label-bearing studies of the 500-study manifest), the
same 226 matched pairs (184 patients, 16 connected components) and — for
generation — the same decoding batches, so differences between checkpoints are
paired by fact or by study and resampled by patient. The pretrained model is
0 %; the adapter snapshots are 25 / 50 / 75 / 100 % of the 1,250 optimizer
steps. Intervals are 95 % patient-clustered percentile bootstrap (2,000
draws); they describe the validation sample only — run-to-run (seed)
variability is NOT_MEASURED. Analysis at commit `b20e30a`.

### 3.1 Fact QA with the correct image

### T1 fact QA accuracy and calibration (monitoring)

| checkpoint | 0 % | 25 % | 50 % | 75 % | 100 % |
|---|---|---|---|---|---|
| accuracy, correct image | 0.845 [0.819, 0.868] | 0.864 [0.839, 0.886] | 0.841 [0.812, 0.865] | 0.846 [0.816, 0.873] | 0.856 [0.829, 0.880] |
| accuracy, no image | 0.525 [0.471, 0.586] | 0.501 [0.451, 0.555] | 0.546 [0.499, 0.598] | 0.546 [0.499, 0.598] | 0.633 [0.596, 0.675] |
| accuracy, constant image | 0.592 [0.544, 0.644] | 0.603 [0.559, 0.651] | 0.603 [0.559, 0.651] | 0.561 [0.514, 0.611] | 0.648 [0.612, 0.689] |
| accuracy, random image | 0.588 [0.549, 0.627] | 0.609 [0.566, 0.649] | 0.579 [0.541, 0.619] | 0.598 [0.558, 0.639] | 0.601 [0.561, 0.642] |
| accuracy advantage vs no image | 0.320 [0.261, 0.372] | 0.363 [0.304, 0.413] | 0.295 [0.239, 0.345] | 0.300 [0.243, 0.353] | 0.224 [0.175, 0.266] |
| accuracy advantage vs constant | 0.253 [0.202, 0.301] | 0.260 [0.207, 0.305] | 0.237 [0.186, 0.282] | 0.284 [0.229, 0.337] | 0.208 [0.162, 0.248] |
| accuracy advantage vs random | 0.257 [0.213, 0.300] | 0.255 [0.209, 0.298] | 0.261 [0.214, 0.304] | 0.248 [0.198, 0.293] | 0.255 [0.208, 0.297] |
| YES recall / NO recall (correct image) | 0.838 / 0.868 | 0.874 / 0.824 | 0.830 / 0.878 | 0.848 / 0.839 | 0.860 / 0.844 |
| mean confidence (correct image) | 0.978 | 0.834 | 0.796 | 0.780 | 0.778 |
| confidence ECE | 0.133 | 0.060 | 0.082 | 0.086 | 0.088 |

* Accuracy with the correct image stays within 0.841–0.864 at every
  checkpoint; no consecutive contrast exceeds 0.024 in absolute size,
  and the overall 0 → 100 % contrast is +0.012 [−0.013, 0.032].
* The model becomes far less confident (mean confidence 0.98 → 0.78) and its
  confidence calibration improves (ECE 0.13 → 0.09; 0.06 at 25 %). YES recall
  stays in 0.83–0.87 and NO recall in 0.82–0.88.
* The accuracy of the three **control** conditions rises (no image 0.525 →
  0.633), so the advantage of having the right image shrinks (§3.2).

### 3.2 Decomposition ΔA = ΔB + ΔV

### T2 A_t, B_t, V_t in nats (log-softmax; monitoring)

| control | quantity | 0 % | 25 % | 50 % | 75 % | 100 % |
|---|---|---|---|---|---|---|
| no image | A_t | -0.747 [-0.883, -0.622] | -0.395 [-0.443, -0.355] | -0.450 [-0.502, -0.407] | -0.439 [-0.485, -0.401] | -0.429 [-0.471, -0.394] |
| no image | B_t | -1.762 [-1.949, -1.567] | -0.875 [-0.948, -0.796] | -0.876 [-0.944, -0.805] | -0.844 [-0.906, -0.778] | -0.829 [-0.887, -0.767] |
| no image | V_t micro | 1.016 [0.802, 1.207] | 0.479 [0.388, 0.562] | 0.426 [0.340, 0.506] | 0.405 [0.325, 0.478] | 0.400 [0.325, 0.468] |
| no image | V_t macro (14 obs.) | 0.871 [-0.751, 3.009] | 0.463 [-0.216, 1.372] | 0.427 [-0.201, 1.392] | 0.422 [-0.007, 1.267] | 0.430 [-0.033, 1.308] |
| constant image | A_t | -0.747 [-0.883, -0.622] | -0.395 [-0.443, -0.355] | -0.450 [-0.502, -0.407] | -0.439 [-0.485, -0.401] | -0.429 [-0.471, -0.394] |
| constant image | B_t | -1.698 [-1.902, -1.484] | -0.831 [-0.907, -0.749] | -0.826 [-0.896, -0.753] | -0.762 [-0.819, -0.703] | -0.742 [-0.794, -0.687] |
| constant image | V_t micro | 0.951 [0.719, 1.156] | 0.435 [0.339, 0.519] | 0.375 [0.287, 0.453] | 0.323 [0.250, 0.390] | 0.313 [0.244, 0.375] |
| constant image | V_t macro (14 obs.) | 0.684 [-1.313, 2.878] | 0.353 [-0.544, 1.182] | 0.321 [-0.448, 0.995] | 0.293 [-0.318, 0.867] | 0.285 [-0.279, 0.867] |
| random image | A_t | -0.747 [-0.883, -0.622] | -0.395 [-0.443, -0.355] | -0.450 [-0.502, -0.407] | -0.439 [-0.485, -0.401] | -0.429 [-0.471, -0.394] |
| random image | B_t | -2.323 [-2.605, -2.044] | -0.940 [-1.035, -0.843] | -1.006 [-1.107, -0.906] | -0.915 [-1.000, -0.834] | -0.893 [-0.973, -0.815] |
| random image | V_t micro | 1.577 [1.284, 1.859] | 0.544 [0.439, 0.647] | 0.556 [0.446, 0.665] | 0.476 [0.382, 0.568] | 0.464 [0.375, 0.550] |
| random image | V_t macro (14 obs.) | 1.510 [0.015, 4.003] | 0.506 [-0.130, 1.392] | 0.527 [-0.031, 1.415] | 0.449 [-0.079, 1.243] | 0.430 [-0.073, 1.214] |

### T2p V_t in probability units: mean p(reference | correct) − mean p(reference | control) (descriptive)

| control | stratum | 0 % | 25 % | 50 % | 75 % | 100 % |
|---|---|---|---|---|---|---|
| no image | all facts | 0.373 [0.327, 0.412] | 0.229 [0.192, 0.263] | 0.197 [0.164, 0.226] | 0.185 [0.153, 0.214] | 0.188 [0.157, 0.215] |
| no image | reference YES | 0.503 [0.454, 0.545] | 0.303 [0.253, 0.349] | 0.244 [0.200, 0.286] | 0.235 [0.190, 0.277] | 0.241 [0.197, 0.280] |
| no image | reference NO | -0.102 [-0.141, -0.065] | -0.041 [-0.081, -0.003] | 0.023 [-0.015, 0.059] | 0.002 [-0.039, 0.041] | -0.008 [-0.051, 0.034] |
| constant image | all facts | 0.257 [0.212, 0.298] | 0.202 [0.162, 0.238] | 0.178 [0.143, 0.209] | 0.168 [0.136, 0.197] | 0.168 [0.138, 0.195] |
| constant image | reference YES | 0.347 [0.290, 0.398] | 0.264 [0.209, 0.312] | 0.217 [0.170, 0.260] | 0.205 [0.158, 0.247] | 0.203 [0.159, 0.243] |
| constant image | reference NO | -0.071 [-0.113, -0.032] | -0.026 [-0.065, 0.014] | 0.033 [-0.002, 0.069] | 0.036 [-0.002, 0.075] | 0.041 [0.001, 0.081] |
| random image | all facts | 0.260 [0.217, 0.303] | 0.199 [0.165, 0.230] | 0.190 [0.158, 0.221] | 0.177 [0.146, 0.205] | 0.176 [0.146, 0.204] |
| random image | reference YES | 0.302 [0.254, 0.351] | 0.230 [0.183, 0.272] | 0.221 [0.175, 0.262] | 0.205 [0.163, 0.245] | 0.205 [0.163, 0.244] |
| random image | reference NO | 0.109 [0.042, 0.183] | 0.085 [0.027, 0.151] | 0.079 [0.031, 0.135] | 0.072 [0.021, 0.128] | 0.072 [0.019, 0.130] |

### T3 V_t by reference class (nats, no-image control; monitoring)

| stratum | 0 % | 25 % | 50 % | 75 % | 100 % |
|---|---|---|---|---|---|
| reference YES | 1.461 [1.192, 1.682] | 0.652 [0.528, 0.763] | 0.545 [0.431, 0.654] | 0.526 [0.418, 0.624] | 0.524 [0.421, 0.618] |
| reference NO | -0.608 [-0.874, -0.334] | -0.151 [-0.237, -0.069] | -0.008 [-0.079, 0.061] | -0.037 [-0.115, 0.039] | -0.051 [-0.132, 0.029] |

### T4 contrasts ΔA = ΔB + ΔV (nats, micro; monitoring)

| contrast | control | ΔA | ΔB | ΔV | Δ accuracy advantage |
|---|---|---|---|---|---|
| 0 % → 25 % | no image | +0.351 [0.254, 0.453] | +0.888 [0.760, 1.005] | -0.536 [-0.664, -0.396] | +0.043 [0.005, 0.081] |
| 0 % → 25 % | constant image | +0.351 [0.254, 0.453] | +0.867 [0.730, 0.997] | -0.516 [-0.647, -0.377] | +0.007 [-0.016, 0.031] |
| 0 % → 25 % | random image | +0.351 [0.254, 0.453] | +1.384 [1.187, 1.577] | -1.032 [-1.229, -0.837] | -0.002 [-0.031, 0.024] |
| 25 % → 50 % | no image | -0.055 [-0.075, -0.039] | -0.002 [-0.013, 0.008] | -0.053 [-0.077, -0.031] | -0.068 [-0.098, -0.036] |
| 25 % → 50 % | constant image | -0.055 [-0.075, -0.039] | +0.005 [-0.005, 0.014] | -0.060 [-0.081, -0.041] | -0.023 [-0.038, -0.008] |
| 25 % → 50 % | random image | -0.055 [-0.075, -0.039] | -0.066 [-0.088, -0.044] | +0.011 [-0.010, 0.031] | +0.006 [-0.016, 0.027] |
| 50 % → 75 % | no image | +0.011 [-0.001, 0.024] | +0.033 [0.026, 0.040] | -0.021 [-0.033, -0.009] | +0.005 [-0.008, 0.017] |
| 50 % → 75 % | constant image | +0.011 [-0.001, 0.024] | +0.063 [0.046, 0.080] | -0.052 [-0.066, -0.037] | +0.047 [0.010, 0.084] |
| 50 % → 75 % | random image | +0.011 [-0.001, 0.024] | +0.091 [0.069, 0.113] | -0.079 [-0.099, -0.059] | -0.014 [-0.030, 0.001] |
| 75 % → 100 % | no image | +0.010 [0.006, 0.015] | +0.015 [0.009, 0.020] | -0.005 [-0.011, 0.002] | -0.077 [-0.103, -0.052] |
| 75 % → 100 % | constant image | +0.010 [0.006, 0.015] | +0.020 [0.014, 0.025] | -0.010 [-0.016, -0.003] | -0.077 [-0.103, -0.052] |
| 75 % → 100 % | random image | +0.010 [0.006, 0.015] | +0.023 [0.016, 0.029] | -0.012 [-0.019, -0.006] | +0.007 [-0.006, 0.022] |
| 0 % → 100 % | no image | +0.318 [0.214, 0.424] | +0.934 [0.788, 1.066] | -0.616 [-0.756, -0.460] | -0.097 [-0.136, -0.058] |
| 0 % → 100 % | constant image | +0.318 [0.214, 0.424] | +0.956 [0.790, 1.111] | -0.638 [-0.791, -0.469] | -0.045 [-0.080, -0.012] |
| 0 % → 100 % | random image | +0.318 [0.214, 0.424] | +1.431 [1.217, 1.637] | -1.113 [-1.317, -0.906] | -0.002 [-0.035, 0.028] |

### T4p the same contrasts in probability units (descriptive)

| contrast | control | ΔA | ΔB | ΔV |
|---|---|---|---|---|
| 0 % → 25 % | no image | -0.084 [-0.101, -0.068] | +0.060 [0.036, 0.083] | -0.144 [-0.166, -0.121] |
| 0 % → 25 % | constant image | -0.084 [-0.101, -0.068] | -0.028 [-0.049, -0.008] | -0.056 [-0.075, -0.037] |
| 0 % → 25 % | random image | -0.084 [-0.101, -0.068] | -0.022 [-0.040, -0.004] | -0.062 [-0.083, -0.041] |
| 25 % → 50 % | no image | -0.041 [-0.048, -0.035] | -0.009 [-0.015, -0.004] | -0.032 [-0.042, -0.022] |
| 25 % → 50 % | constant image | -0.041 [-0.048, -0.035] | -0.017 [-0.022, -0.014] | -0.024 [-0.032, -0.016] |
| 25 % → 50 % | random image | -0.041 [-0.048, -0.035] | -0.033 [-0.039, -0.028] | -0.008 [-0.014, -0.003] |
| 50 % → 75 % | no image | -0.007 [-0.012, -0.003] | +0.004 [0.002, 0.007] | -0.012 [-0.015, -0.008] |
| 50 % → 75 % | constant image | -0.007 [-0.012, -0.003] | +0.002 [-0.003, 0.007] | -0.009 [-0.013, -0.006] |
| 50 % → 75 % | random image | -0.007 [-0.012, -0.003] | +0.007 [0.002, 0.011] | -0.014 [-0.018, -0.009] |
| 75 % → 100 % | no image | +0.002 [0.001, 0.004] | -0.000 [-0.003, 0.002] | +0.002 [0.000, 0.005] |
| 75 % → 100 % | constant image | +0.002 [0.001, 0.004] | +0.002 [-0.000, 0.005] | -0.000 [-0.002, 0.003] |
| 75 % → 100 % | random image | +0.002 [0.001, 0.004] | +0.003 [0.001, 0.004] | -0.001 [-0.003, 0.002] |
| 0 % → 100 % | no image | -0.130 [-0.149, -0.114] | +0.055 [0.025, 0.083] | -0.185 [-0.211, -0.159] |
| 0 % → 100 % | constant image | -0.130 [-0.149, -0.114] | -0.041 [-0.071, -0.013] | -0.089 [-0.114, -0.065] |
| 0 % → 100 % | random image | -0.130 [-0.149, -0.114] | -0.046 [-0.067, -0.025] | -0.084 [-0.108, -0.061] |

Reading:

* **The no-image model changes far more than the with-image model.** From
  0 % to 25 %, B (likelihood of the reference answer without any image)
  rises by 0.89 nats while A rises by 0.35; the constant-image and
  random-image controls behave the same way (ΔB 0.87 and 1.38). The model
  learns the label priors and the question style of this dataset — most of
  that is visible without any image.
* **V_t, the log-likelihood difference, halves in the first quarter** and
  then drifts down slowly (no image: 1.02 → 0.48 → 0.43 → 0.41 → 0.40;
  random image: 1.58 → 0.54 → 0.56 → 0.48 → 0.46). The 0 → 25 % and the
  0 → 100 % contrasts have intervals entirely below zero under all three
  controls (0 → 100 %, no image: −0.616 [−0.756, −0.460]).
* **Part of that fall is a confidence effect, but not all of it.** In
  probability units the with-image probability of the reference answer
  *decreases* (ΔA −0.130 [−0.149, −0.114]) while accuracy is unchanged, and
  the no-image probability increases slightly (ΔB +0.055 [0.025, 0.083]):
  the model hedges where it used to be certain. The accuracy-based image
  advantage — accuracy with the image minus accuracy under the control — is
  free of answer sharpness, and it does **not** increase under any control.
  Against the no-image and constant-image controls it falls (no image
  0.32 / 0.36 / 0.30 / 0.30 / 0.22, 0 → 100 % Δ −0.097 [−0.136, −0.058];
  constant image Δ −0.045 [−0.080, −0.012]); against the random image it is
  unchanged (Δ −0.002 [−0.035, 0.028]). The fall sits on the control side:
  without an image the trained model answers YES far more often (YES recall
  without an image 0.40 → 0.57; accuracy 0.525 → 0.633, Δ +0.108
  [0.075, 0.139]) — the label priors again — while accuracy with the correct
  image does not move.
* **By reference class**, V_t for YES-referenced facts falls (no image
  1.46 → 0.52 [0.42, 0.62]) while for NO-referenced facts it moves from
  −0.61 toward 0 (−0.05 [−0.13, 0.03]): at 0 % the image *lowered* the
  likelihood of the correct answer for explicit negatives because the
  no-image default was already "NO"; after SFT the two strata differ less.

### 3.3 Per observation (no-image control)

### T8 per observation (no-image control, monitoring): V_t at 0 % and 100 %, ΔV; accuracy at both

| observation | n | V_t 0 % | V_t 100 % | ΔV 0 %→100 % | accuracy 0 % | accuracy 100 % |
|---|---|---|---|---|---|---|
| no_finding | 212 | -0.003 [-0.209, 0.179] | 0.014 [-0.020, 0.048] | +0.017 [-0.145, 0.202] | 0.910 | 0.953 |
| pleural_effusion | 117 | 1.838 [1.302, 2.226] | 0.794 [0.569, 0.950] | -1.045 [-1.303, -0.693] | 0.880 | 0.863 |
| edema | 95 | 2.250 [1.347, 3.105] | 0.840 [0.563, 1.108] | -1.409 [-2.013, -0.755] | 0.737 | 0.747 |
| support_devices | 93 | 3.379 [2.990, 3.791] | 1.321 [1.208, 1.423] | -2.058 [-2.385, -1.763] | 0.925 | 0.882 |
| lung_opacity | 91 | 0.102 [-0.111, 0.254] | 0.219 [0.086, 0.327] | +0.117 [0.013, 0.230] | 0.901 | 0.813 |
| cardiomegaly | 73 | 1.373 [0.576, 2.009] | 0.225 [0.122, 0.320] | -1.148 [-1.710, -0.443] | 0.781 | 0.849 |
| atelectasis | 68 | 1.087 [0.704, 1.312] | 0.011 [-0.007, 0.026] | -1.076 [-1.302, -0.708] | 0.971 | 0.971 |
| pneumothorax | 68 | -0.264 [-0.781, 0.318] | 0.132 [-0.017, 0.294] | +0.396 [-0.091, 0.874] | 0.824 | 0.853 |
| pneumonia | 64 | 0.536 [-0.388, 1.408] | 0.236 [-0.030, 0.504] | -0.300 [-0.938, 0.382] | 0.719 | 0.688 |
| consolidation | 30 | 0.905 [0.005, 1.727] | 0.293 [0.116, 0.470] | -0.612 [-1.279, 0.113] | 0.867 | 0.833 |
| lung_lesion | 19 | -0.485 [-2.269, 0.515] | 0.113 [-0.165, 0.263] | +0.599 [-0.303, 2.166] | 0.316 | 0.737 |
| enlarged_cardiomediastinum | 14 | 0.742 [-0.101, 1.578] | 0.600 [0.410, 0.812] | -0.142 [-1.147, 0.890] | 0.857 | 1.000 |
| fracture | 7 | -0.806 [-1.508, -0.113] | -0.056 [-0.265, 0.168] | +0.751 [0.114, 1.475] | 0.286 | 0.286 |
| pleural_other | 2 | 1.546 [0.000, 2.656] | 1.281 [0.000, 1.442] | -0.265 [-1.214, 0.684] | 0.000 | 0.500 |
| **all facts (micro)** | 953 | 1.016 [0.802, 1.207] | 0.400 [0.325, 0.468] | -0.616 [-0.756, -0.460] | 0.845 | 0.856 |
| **macro over observations** | 14 | 0.871 [-0.751, 3.009] | 0.430 [-0.033, 1.308] | -0.441 [-1.847, 0.743] | — | — |

* V_t falls most for support_devices, edema, cardiomegaly, atelectasis and
  pleural effusion — the observations whose no-image answers were most
  extremely wrong at 0 % — and rises (toward zero or above) for fracture,
  lung_lesion and lung_opacity, whose correct-image answers were pulled
  *away* from the reference by the image at 0 %.
* Accuracy per observation moves in both directions (largest: lung_lesion
  0.316 → 0.737 on 19 facts, lung_opacity 0.901 → 0.813 on 91, no_finding
  0.910 → 0.953 on 212, cardiomegaly 0.781 → 0.849 on 73); nothing
  resembling a uniform improvement appears.

### 3.4 Matched opposite pairs

### T5 matched opposite pairs (monitoring)

| quantity | 0 % | 25 % | 50 % | 75 % | 100 % |
|---|---|---|---|---|---|
| pairs / patients / connected components | 226 / 184 / 16 | 226 / 184 / 16 | 226 / 184 / 16 | 226 / 184 / 16 | 226 / 184 / 16 |
| S = mean Δp(YES), pair-level interval (descriptive) | 0.425 [0.359, 0.492] | 0.330 [0.287, 0.374] | 0.313 [0.272, 0.354] | 0.294 [0.256, 0.332] | 0.295 [0.255, 0.332] |
| S, patient-component interval | 0.425 [0.008, 0.451] | 0.330 [0.042, 0.349] | 0.313 [0.035, 0.331] | 0.294 [0.051, 0.310] | 0.295 [0.057, 0.309] |
| D = mean Δlog p_norm(YES) | 3.269 [1.449, 3.516] | 1.065 [0.542, 1.120] | 1.131 [0.506, 1.176] | 0.935 [0.458, 0.981] | 0.911 [0.471, 0.995] |
| pairs with D > 0 | 0.814 [0.615, 0.875] | 0.819 [0.630, 0.944] | 0.836 [0.667, 0.875] | 0.841 [0.667, 0.875] | 0.832 [0.706, 0.909] |

| contrast | ΔD | ΔS | Δ pairwise discrimination |
|---|---|---|---|
| 0 % → 25 % | -2.204 [-2.522, -0.804] | -0.095 [-0.149, 0.051] | +0.004 [-0.062, 0.167] |
| 25 % → 50 % | +0.066 [-0.105, 0.079] | -0.017 [-0.029, 0.022] | +0.018 [-0.111, 0.077] |
| 50 % → 75 % | -0.196 [-0.207, -0.025] | -0.019 [-0.022, 0.030] | +0.004 [0.000, 0.005] |
| 75 % → 100 % | -0.024 [-0.030, 0.068] | +0.000 [-0.001, 0.014] | -0.009 [-0.014, 0.091] |
| 0 % → 100 % | -2.357 [-2.639, -0.865] | -0.130 [-0.149, 0.065] | +0.018 [-0.062, 0.207] |

| observation (pairs) | 0 % | 25 % | 50 % | 75 % | 100 % |
|---|---|---|---|---|---|
| pneumonia | 0.348 (45) | 0.254 (45) | 0.237 (45) | 0.216 (45) | 0.222 (45) |
| pleural_effusion | 0.761 (44) | 0.560 (44) | 0.563 (44) | 0.512 (44) | 0.500 (44) |
| edema | 0.459 (44) | 0.414 (44) | 0.324 (44) | 0.348 (44) | 0.357 (44) |
| cardiomegaly | 0.327 (24) | 0.201 (24) | 0.283 (24) | 0.238 (24) | 0.237 (24) |
| pneumothorax | 0.172 (21) | 0.173 (21) | 0.152 (21) | 0.128 (21) | 0.128 (21) |
| consolidation | 0.518 (17) | 0.412 (17) | 0.350 (17) | 0.343 (17) | 0.346 (17) |
| support_devices | 0.359 (9) | 0.184 (9) | 0.135 (9) | 0.139 (9) | 0.132 (9) |
| enlarged_cardiomediastinum | 0.407 (8) | 0.344 (8) | 0.450 (8) | 0.393 (8) | 0.381 (8) |
| lung_opacity | 0.160 (5) | 0.169 (5) | 0.155 (5) | 0.144 (5) | 0.142 (5) |
| lung_lesion | -0.008 (4) | -0.087 (4) | -0.111 (4) | -0.101 (4) | -0.107 (4) |
| fracture | -0.260 (3) | 0.018 (3) | 0.017 (3) | 0.034 (3) | 0.052 (3) |
| atelectasis | -0.000 (2) | -0.009 (2) | -0.012 (2) | -0.009 (2) | -0.023 (2) |

* The share of pairs whose positive image scores higher on the target than
  the negative image (D > 0) is 0.81 → 0.82 → 0.84 → 0.84 → 0.83 (0 → 100 %
  Δ +0.018 [−0.062, 0.207]): unchanged within wide intervals (16 connected
  patient components).
* The magnitude measures fall with the answer sharpness: S 0.43 → 0.29
  (patient-component interval [0.06, 0.31]; pair-level descriptive
  −0.130 [−0.149, 0.065]) and D 3.27 → 0.91 (Δ −2.36 [−2.64, −0.87]).
* Per observation, S decreases most for pleural effusion (0.76 → 0.50),
  pneumonia (0.35 → 0.22), support devices (0.36 → 0.13) and cardiomegaly
  (0.33 → 0.24); it is roughly flat for pneumothorax (0.17 → 0.13) and lung
  opacity (0.16 → 0.14); consolidation falls from 0.52 to 0.35.

### 3.5 Non-target disturbance

### T6 non-target disturbance: mean |Δp(YES)| on the non-target observations (monitoring)

| replaced image | 0 % | 25 % | 50 % | 75 % | 100 % |
|---|---|---|---|---|---|
| no image | 0.470 [0.421, 0.513] | 0.294 [0.252, 0.331] | 0.251 [0.218, 0.281] | 0.243 [0.208, 0.274] | 0.246 [0.212, 0.277] |
| constant image | 0.367 [0.310, 0.417] | 0.288 [0.246, 0.324] | 0.249 [0.215, 0.279] | 0.237 [0.205, 0.265] | 0.233 [0.203, 0.261] |
| random image | 0.172 [0.117, 0.223] | 0.153 [0.127, 0.180] | 0.160 [0.134, 0.186] | 0.153 [0.129, 0.178] | 0.151 [0.127, 0.175] |
| matched opposite image | 0.187 [0.147, 0.595] | 0.156 [0.072, 0.193] | 0.158 [0.057, 0.160] | 0.155 [0.029, 0.157] | 0.154 [0.034, 0.180] |

Replacing the image moves the answers on the *non-target* observations less
after SFT (no image 0.47 → 0.25; constant 0.37 → 0.23; random 0.17 → 0.15;
matched opposite 0.19 → 0.15), again consistent with less extreme
probabilities rather than with a change in which answers are right.

### 3.6 Report generation

### T7 report generation along training (monitoring subset; same decoding batches at every checkpoint)

| quantity | 0 % | 25 % | 50 % | 75 % | 100 % |
|---|---|---|---|---|---|
| reports | 492 | 492 | 492 | 492 | 492 |
| words per report | 54.3 | 31.0 | 24.8 | 30.3 | 27.0 |
| outputs < 10 words | 0.000 | 0.000 | 0.116 | 0.002 | 0.016 |
| abstention rule (short or no parsable mention) | 0.000 | 0.033 | 0.228 | 0.098 | 0.315 |
| teacher-forced validation report loss | 2.715 | 1.094 | 1.042 | 1.018 | 1.010 |
| CheXbert macro F1 (5 main obs.) | 0.3569 | 0.3411 | 0.2433 | 0.2995 | 0.2463 |
| CheXbert micro F1 | 0.5731 | 0.5408 | 0.3992 | 0.4747 | 0.4193 |
| CheXbert macro precision / recall | 0.314 / 0.419 | 0.338 / 0.346 | 0.365 / 0.186 | 0.389 / 0.248 | 0.362 / 0.193 |
| CheXbert F1 cardiomegaly | 0.500 | 0.454 | 0.400 | 0.382 | 0.405 |
| CheXbert F1 edema | 0.560 | 0.517 | 0.275 | 0.477 | 0.256 |
| CheXbert F1 pleural effusion | 0.724 | 0.735 | 0.542 | 0.638 | 0.570 |
| CheXbert F1 consolidation / enlarged cardiomediastinum | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 |
| BLEU-4 / METEOR / ROUGE-L / CIDEr | 0.092 / 0.157 / 0.260 / 0.148 | 0.076 / 0.129 / 0.270 / 0.250 | 0.063 / 0.113 / 0.259 / 0.335 | 0.080 / 0.127 / 0.275 / 0.316 | 0.067 / 0.115 / 0.256 / 0.291 |
| rule-parsed positive F1 (unaudited) | 0.524 | 0.494 | 0.383 | 0.450 | 0.422 |
| rule-parsed positive omission (unaudited) | 0.446 | 0.550 | 0.722 | 0.637 | 0.679 |
| rule-parsed unsupported positive (unaudited) | 0.503 | 0.453 | 0.385 | 0.406 | 0.383 |
| distinct outputs (post hoc, A5) | 336 | 306 | 216 | 262 | 245 |
| share of the most frequent output (post hoc) | 0.098 | 0.220 | 0.254 | 0.278 | 0.187 |
| share of the three most frequent outputs (post hoc) | 0.187 | 0.313 | 0.360 | 0.378 | 0.400 |
| header-only outputs, n (share); AP / PA studies (post hoc) | 0 (0.000); 0 / 0 of 256 / 236 | 2 (0.004); 2 / 0 of 256 / 236 | 70 (0.142); 70 / 0 of 256 / 236 | 6 (0.012); 6 / 0 of 256 / 236 | 42 (0.085); 42 / 0 of 256 / 236 |
| most frequent output: references with no finding / with another positive observation (post hoc) | 36 / 11 of 48 | 83 / 17 of 108 | 101 / 18 of 125 | 110 / 17 of 137 | 57 / 25 of 92 |
| header-only outputs: references with another positive observation (post hoc) | 0 of 0 | 2 of 2 | 62 of 70 | 5 of 6 | 36 of 42 |

| contrast | Δ CheXbert macro F1 | Δ CheXbert micro F1 | Δ words | Δ report loss | Δ macro F1 without header-only studies (post hoc; studies excluded) |
|---|---|---|---|---|---|
| 0 % → 25 % | -0.016 [-0.047, 0.010] | -0.032 [-0.074, 0.006] | -23.3 [-27.1, -19.8] | -1.620 [-1.671, -1.574] | -0.017 (2) |
| 25 % → 50 % | -0.098 [-0.156, -0.034] | -0.142 [-0.228, -0.055] | -6.2 [-8.1, -4.1] | -0.053 [-0.059, -0.047] | -0.023 (70) |
| 50 % → 75 % | +0.056 [0.005, 0.108] | +0.076 [0.010, 0.146] | +5.5 [2.9, 8.1] | -0.024 [-0.027, -0.020] | -0.004 (70) |
| 75 % → 100 % | -0.053 [-0.092, -0.015] | -0.055 [-0.116, 0.002] | -3.3 [-4.8, -1.9] | -0.008 [-0.009, -0.007] | -0.022 (42) |
| 0 % → 100 % | -0.111 [-0.156, -0.064] | -0.154 [-0.230, -0.081] | -27.3 [-30.8, -23.9] | -1.704 [-1.755, -1.660] | -0.072 (42) |

* The teacher-forced validation loss falls from 2.72 to 1.09 in the first
  quarter and then barely moves (1.01 at 100 %): the model has learned the
  report distribution of this corpus.
* Free-running generation does not improve with it. Reports shorten by 27
  words (54.3 → 27.0; the reference averages 48.8), adopt the corpus style
  and concentrate on a few stock texts (post-hoc block, addendum A5): 336
  distinct outputs at 0 % against 245 at 100 %; the most frequent output is
  9.8 % of the studies at 0 % and 18.7 % at 100 %, the three most frequent
  18.7 % and 40.0 %.
* Two failure modes appear along the epoch. (i) *Early termination after the
  examination header*: an output that consists only of the examination line
  ("Portable AP upright chest film ___ at 10:55 is submitted." — the clock
  time is not in the input): 0 at 0 %, 70 (14.2 %) at 50 %, 6 at 75 %, 42
  (8.5 %) at 100 % — at every checkpoint exclusively on AP / portable
  studies (42 of 256 AP studies and 0 of 236 PA studies at 100 %), and on
  studies whose reference report states a positive finding in 62 of 70 cases
  at 50 % and 36 of 42 at 100 %. On the full validation population at 100 %:
  96 of 605 AP studies, 0 of 526 PA studies, 86 of the 96 with a positive
  reference finding. (ii)
  *Stock normal reports*: at 100 % the most frequent output (15 words,
  "The lungs are clear. The cardiomediastinal silhouette is within normal
  limits. No acute osseous abnormalities.") is written for 92 studies, 57 of
  which have "no finding" in their reference and 25 of which have another
  positive reference observation (43 % of all 492 studies have "no finding"
  in the reference); 16 studies get only "Compared to the prior study there
  is no significant interval change."
* CheXbert agreement falls: macro F1 0.357 → 0.341 → 0.243 → 0.300 → 0.246
  (0 → 100 % Δ −0.111 [−0.156, −0.064]; micro 0.573 → 0.419, Δ −0.154
  [−0.230, −0.081]). The dip and the recovery in the middle of the epoch are
  the header-only failure: without the studies whose output is a bare header
  in either checkpoint (post hoc, point estimates) the 25 → 50 % fall
  shrinks from −0.098 to −0.023 and the 50 → 75 % recovery from +0.056 to
  −0.004. The rest of the fall is slow (75 → 100 % −0.053 → −0.022; 0 → 100 %
  −0.111 → −0.072; on the full validation population −0.095 → −0.058). Macro
  recall drops from 0.419 to 0.193 while precision rises (0.314 → 0.362):
  the trained model states less. Consolidation and enlarged
  cardiomediastinum have F1 = 0 at every checkpoint.
* Overlap metrics move in both directions (BLEU-4 0.092 → 0.067, METEOR
  0.157 → 0.115, ROUGE-L 0.260 → 0.256, CIDEr 0.148 → 0.291).
* The rule-parsed omission and unsupported-finding rates are descriptive
  only (unaudited parser): positive omission rises from 0.45 to 0.68 (0.72 at
  50 %), unsupported positives fall from 0.50 to 0.38.

## 4. Endpoints on the full validation population (0 % vs 100 %)

### T9 endpoint population (full validation: 2198 facts, 433 patients)

| quantity | 0 % | 100 % |
|---|---|---|
| accuracy, correct image | 0.848 [0.833, 0.864] | 0.851 [0.832, 0.868] |
| accuracy, no image | 0.517 [0.479, 0.560] | 0.646 [0.619, 0.679] |
| accuracy advantage vs no image | 0.331 [0.287, 0.369] | 0.205 [0.167, 0.238] |
| accuracy advantage vs constant / random image | 0.254 [0.216, 0.287] / 0.245 [0.216, 0.272] | 0.192 [0.155, 0.224] / 0.224 [0.189, 0.254] |
| YES recall / NO recall | 0.842 / 0.875 | 0.849 / 0.861 |
| V_t no image | 1.022 [0.872, 1.155] | 0.372 [0.322, 0.419] |
| V_t constant | 0.927 [0.763, 1.078] | 0.285 [0.239, 0.330] |
| V_t random | 1.484 [1.293, 1.672] | 0.420 [0.359, 0.477] |
| V_t macro no image | 0.870 [-0.704, 2.996] | 0.389 [-0.017, 1.318] |
| mean confidence / ECE | 0.976 / 0.130 | 0.769 / 0.094 |
| S pair-level (descriptive) | 0.427 [0.370, 0.481] | 0.286 [0.252, 0.319] |
| D matched pairs | 3.305 [2.018, 5.049] | 0.903 [0.465, 1.085] |
| words per report | 57.0 | 27.9 |
| outputs < 10 words | 0.000 | 0.014 |
| teacher-forced report loss | 2.738 | 1.019 |
| CheXbert macro / micro F1 | 0.3448 / 0.5394 | 0.2495 / 0.4244 |
| CheXbert macro precision / recall | 0.319 / 0.396 | 0.359 / 0.199 |
| BLEU-4 / METEOR / ROUGE-L / CIDEr | 0.090 / 0.156 / 0.258 / 0.141 | 0.068 / 0.116 / 0.253 / 0.252 |
| rule-parsed positive omission / unsupported | 0.458 / 0.534 | 0.688 / 0.445 |
| distinct outputs; share of the most frequent / three most frequent (post hoc) | 766; 0.100 / 0.184 | 558; 0.173 / 0.363 |
| header-only outputs, n (share); AP / PA studies (post hoc) | 0 (0.000); 0 / 0 of 605 / 526 | 96 (0.085); 96 / 0 of 605 / 526 |
| report source | this run's generation | this run's generation |

| endpoint contrast | control | ΔA | ΔB | ΔV | Δ accuracy | Δ accuracy advantage |
|---|---|---|---|---|---|---|
| 0 % → 100 % | no image | +0.287 [0.218, 0.355] | +0.936 [0.834, 1.025] | -0.649 [-0.748, -0.542] | +0.003 [-0.014, 0.017] | -0.126 [-0.160, -0.096] |
| 0 % → 100 % | constant image | +0.287 [0.218, 0.355] | +0.929 [0.803, 1.039] | -0.642 [-0.753, -0.520] | +0.003 [-0.014, 0.017] | -0.062 [-0.089, -0.037] |
| 0 % → 100 % | random image | +0.287 [0.218, 0.355] | +1.351 [1.211, 1.489] | -1.065 [-1.203, -0.927] | +0.003 [-0.014, 0.017] | -0.021 [-0.044, -0.001] |

| endpoint contrast | control | ΔV, YES-referenced | ΔV, NO-referenced |
|---|---|---|---|
| 0 % → 100 % | no image | -0.948 [-1.064, -0.827] | +0.522 [0.397, 0.661] |
| 0 % → 100 % | constant image | -0.934 [-1.067, -0.795] | +0.499 [0.373, 0.639] |
| 0 % → 100 % | random image | -1.164 [-1.321, -1.003] | -0.674 [-0.967, -0.421] |

| endpoint contrast | Δ CheXbert macro F1 | Δ micro F1 | Δ words | Δ report loss | Δ abstention | Δ macro F1 without header-only studies (post hoc; studies excluded) |
|---|---|---|---|---|---|---|
| 0 % → 100 % | -0.095 [-0.128, -0.057] | -0.115 [-0.161, -0.066] | -29.1 [-32.2, -26.1] | -1.719 [-1.757, -1.682] | +0.279 [0.248, 0.310] | -0.058 (96) |

| endpoint contrast | ΔD | ΔS | Δ pairwise discrimination |
|---|---|---|---|
| 0 % → 100 % | -2.401 [-4.063, -1.477] | -0.142 [-0.370, -0.076] | +0.012 [-0.154, 0.154] |

On the full validation population (2,198 facts, 323 pairs, 1,131 reports) the
0 % → 100 % picture is the same: accuracy +0.003 [−0.014, 0.017]; V_t −0.649
[−0.748, −0.542] (YES-referenced −0.948 [−1.064, −0.827], NO-referenced
+0.522 [0.397, 0.661]); accuracy advantage 0.331 → 0.205 against no image
(Δ −0.126 [−0.160, −0.096]), smaller falls against the constant and random
images; S 0.427 → 0.286 (Δ −0.142 [−0.370, −0.076]), D 3.31 → 0.90, pairwise
discrimination 0.817 → 0.830 (Δ +0.012 [−0.154, 0.154]; 12 clusters);
CheXbert macro −0.095 [−0.128, −0.057], micro −0.115 [−0.161, −0.066];
reports 29 words shorter; abstention rule +0.279 [0.248, 0.310]. The report
comparison here is between the two endpoint runs' own generation passes
(different decoding batches from the monitoring passes); the paired
same-batch contrast is the monitoring one in §3.6.

## 5. Figures

All generated by `scripts/phase3a_analyze.py` from `dynamics.json`
(`<outputs_root>/phase3a/figures/`, copies under `docs/figures/phase3a/`
and `<figures_root>/phase3a/`); monitoring population unless stated; every
panel carries "PILOT_ONLY" and a note that the references are report-derived.

| figure | content |
|---|---|
| `fig0_training.png` | training loss, learning rate, gradient norm, supervised tokens, seconds per step (training report) |
| `fig1_report_generation.png` | CheXbert macro / micro F1 and rule-parsed positive F1 along training |
| `fig2_fact_qa.png` | fact-QA accuracy under the four image conditions |
| `fig3_correct_image_likelihood.png` | A_t (log-likelihood of the reference answer with the correct image) |
| `fig4_control_likelihood.png` | B_t under the three controls |
| `fig5_visual_contribution.png` | V_t, micro and macro, for the three controls |
| `fig6_matched_sensitivity.png` | matched-pair sensitivity S_t |
| `fig7_matched_discrimination_and_disturbance.png` | D_t, pairwise discrimination, non-target disturbance |

![fact QA](figures/phase3a/fig2_fact_qa.png)

![A_t](figures/phase3a/fig3_correct_image_likelihood.png)

![B_t](figures/phase3a/fig4_control_likelihood.png)

![V_t](figures/phase3a/fig5_visual_contribution.png)

![report generation](figures/phase3a/fig1_report_generation.png)

![matched pairs](figures/phase3a/fig6_matched_sensitivity.png)

![matched pairs and disturbance](figures/phase3a/fig7_matched_discrimination_and_disturbance.png)

## 6. What the pilot supports, and what it does not

**Supported at pilot level (one seed, one epoch, 13.8 % of the training
split, report-derived references):**

1. Standard report SFT on 20,000 studies does **not** improve fact-QA
   agreement with the report-derived labels (accuracy 0.845 → 0.856 on 953
   facts, Δ +0.012 [−0.013, 0.032]; 0.848 → 0.851 on 2,198 facts, Δ +0.003
   [−0.014, 0.017]); 94 of the 333 initially wrong facts are repaired and 88
   of the 1,865 initially right ones damaged
   (`docs/phase3a_statistical_feasibility.md` §6).
2. It does **not** increase the visual contribution. The log-likelihood
   difference V_t falls by 61 % (no image) over the epoch and by 53 % in its
   first quarter; in probability units it falls from 0.37 to 0.19; the
   accuracy-based image advantage never rises and falls against the no-image
   and constant-image controls; matched-pair S and D fall; pairwise
   discrimination is unchanged within wide intervals.
3. The largest change is in the **no-image** behaviour: the model learns the
   label priors and the question style (ΔB ≫ ΔA; accuracy without an image
   +0.108), and its answers become less extreme.
4. Teacher-forced report likelihood improves (2.72 → 1.01) while
   free-running report agreement does not: CheXbert macro F1 0.357 → 0.246
   (Δ −0.111 [−0.156, −0.064]) with a transient early-termination failure at
   mid-training, 8.5 % header-only outputs (AP studies only) and 40 % of the
   studies receiving one of three stock texts at the end (post hoc).

**Not established:** any causal claim (the decomposition is algebraic, not a
mediation analysis); anything about image truth (references are
report-derived); anything about other seeds, other data scales or other
hyper-parameters (one run); anything about the auxiliary-supervision arms
(none trained).

**Relation to the hypotheses (none of H0–H6 is tested here).** The direction
of the observations is the one H0 predicts for the visual side (control
performance rises, visual sensitivity does not), but the first half of H0 —
report SFT *improving* report agreement — did not occur in this run: only the
teacher-forced likelihood improved, while agreement with the reference report
fell. What is contradicted, at pilot level, is the expectation that
text-dominated SFT raises the visual contribution along training: under every
control and in both units it fell. A single seed can decide neither way; the
contradiction is reported as observed.
