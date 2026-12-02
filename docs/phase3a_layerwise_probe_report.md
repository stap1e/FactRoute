# Phase 3A layer-wise probe report — the M3 chain on the B1 pilot (Task H) (PILOT_ONLY)

Status: **PILOT_OBSERVED** for two checkpoints (pretrained model = 0 %, B1
pilot at 100 %) of one run and one seed. The candidate types below are
*Candidates* from two instruments, never confirmed failure types; every
reference label is report-derived (CheXpert labeler on the report), so
"decodable" means "linearly predictable from the representation on this
population", not "seen on the image".

Sources: `<outputs_root>/probes/phase3a_m3_step0000.npz` and
`…_step1250.npz` (feature caches),
`<outputs_root>/phase3a/m3/{step0000,step1250}/` (probe outputs),
`…/m3/step0000_states.json`, `…/step1250_states.json` (candidate types),
`…/metrics/m3_frozen_path_verification.json`; written by
`scripts/phase3a_m3.py` and `scripts/train_probe.py`. Revision labels: the
pretrained-model feature cache `0ff8f07`, the final-checkpoint cache
`2fba5a9` (started at `a76125a`; extraction path identical), the
pretrained-model probes `2fba5a9`, the final-checkpoint probes and both
candidate-type files `70be143`, the verification `b20e30a` (probe-fitting
and typing code identical between these revisions).

## 1. Question and chain

Does one epoch of report SFT change **what the visual representations
encode** and **whether what is encoded reaches the answer**? The chain, per
study: SigLIP vision tower (mean-pooled patches) → projector (pooled tokens)
→ language-model image tokens at layers 25 / 50 / 75 / 100 % → language-
model question tokens at the same depths → the model's direct fact answer
(candidate scores) → the generated report. LoRA setting A trains only the
language model, so the vision tower and projector must be bit-identical at
both checkpoints (§3); everything from the image tokens onward may change.

## 2. Common population

| split | manifest | studies | patients | role |
|---|---|---|---|---|
| train | `m3_train_1500_from_pilot_seed2026.jsonl` (`28168bf2…`) | 1,500 | 583 | probes fitted here (inside the pilot's training population: their *reports* were seen by the trained model; their *labels* were never used for training) |
| val | `val_monitor_500_seed2026.jsonl` (`07395c24…`) | 500 | 201 | scored once |

Both caches hold the same studies in the same order (verified in §3); the
definite facts (reference YES / NO) are the 953 facts of the monitoring
population. No image was missing in either cache.

## 3. Frozen-path verification

Status: **ENGINEERING_VERIFIED** — the vision tower and the projector are
bit-identical at the two checkpoints, on the same studies in the same order
(`<outputs_root>/phase3a/metrics/m3_frozen_path_verification.json`,
`scripts/phase3a_m3.py verify`, commit `b20e30a`).

| check | pretrained model (0 %) | final checkpoint (100 %) |
|---|---|---|
| feature cache | `phase3a_m3_step0000.npz`, sha256 `1e0527ae…` | `phase3a_m3_step1250.npz`, sha256 `c220e97f…` |
| checkpoint identity | base `config.json` sha1 `e7fd455ed9ac13bd` | the same base, adapter `ckpt_final` (sha1 `b022b3d120d9dadd`) |
| frozen path (vision tower + projector): tensors / parameters / SHA-256 | 440 / 419,820,400 / `b713b486…` | 440 / 419,820,400 / `b713b486…` — **identical** |
| studies | train `m3_train_1500_from_pilot_seed2026` (`28168bf2…`), val `val_monitor_500_seed2026` (`07395c24…`) | the same manifests, the same order |
| preprocessing | equal | equal |
| trainable tensors inside the frozen path | none | none |

| representation, max |Δ| between the two caches | train, 1,500 studies | val, 500 studies |
|---|---|---|
| vision tower (pooled patches) | **0.0** | **0.0** |
| projector (pooled tokens) | **0.0** | **0.0** |
| LM image tokens, layer 25 / 50 / 75 / 100 % | 2,068 / 5,557 / 5,033 / 67 | 2,058 / 5,196 / 4,585 / 66 |

The LM image-token features change because the LoRA adapter sits in the
language model (expected; the magnitudes are those of the residual stream).
Two consequences for everything below: the probes on the vision tower and on
the projector are **one measurement, not two** — nothing on that path could
learn — and any change of a candidate type between the checkpoints can only
come from the model's direct answer.

## 4. Probe protocol (as run)

* Logistic regression on each feature (dimension 2,560 for the LM and projector features, 1,152 for the vision tower), one probe per observation × feature × checkpoint.
* Regularisation C ∈ {0.01, 0.1, 1, 10} chosen by patient-grouped 5-fold cross-validation **inside the training rows**; the validation split is scored once and never ranks anything.
* Decision threshold **0.5 fixed** (preregistered) and, as a labelled supplement (addendum A4), a threshold **cross-fitted inside the training rows** (Youden's J on patient-grouped out-of-fold training scores).
* Support rule: ≥ 30 rows of each class in training and ≥ 10 / 10 in validation; observations below it are NOT probed and reported with their counts.
* Controls on validation: class-prior predictor and 20 shuffled-label probes.
* Reference instruments: the model's direct fact answer on the same studies; the rule-parsed generated report is shown by `train_probe.py` but is an **unaudited** instrument and is not used for typing.
* Metrics: AUROC and AUPRC are threshold-free; balanced accuracy and macro-F1 depend on the threshold and are reported for both rules.

## 5. Results

### P1 probes with support (validation scored once)

| observation | feature | AUROC 0 % | AUROC 100 % | AUPRC 0 % | AUPRC 100 % | balanced acc. at 0.5: 0 % / 100 % | cross-fitted thr.: 0 % / 100 % | balanced acc. at it: 0 % / 100 % | shuffled-label AUROC 0 % / 100 % | class-prior AUPRC |
|---|---|---|---|---|---|---|---|---|---|---|
| cardiomegaly | vision tower (pooled patches) | 0.836 | 0.836 | 0.958 | 0.958 | 0.624 / 0.624 | 0.679 / 0.679 | 0.706 / 0.706 | 0.477 / 0.477 | 0.794 |
| cardiomegaly | projector (pooled tokens) | 0.847 | 0.847 | 0.961 | 0.961 | 0.624 / 0.624 | 0.726 / 0.726 | 0.722 / 0.722 | 0.476 / 0.476 | 0.794 |
| cardiomegaly | LM image tokens, layer 25 % | 0.807 | 0.809 | 0.942 | 0.941 | 0.640 / 0.615 | 0.861 / 0.985 | 0.705 / 0.795 | 0.470 / 0.473 | 0.794 |
| cardiomegaly | LM image tokens, layer 50 % | 0.821 | 0.811 | 0.948 | 0.946 | 0.631 / 0.664 | 0.844 / 0.996 | 0.756 / 0.697 | 0.490 / 0.477 | 0.794 |
| cardiomegaly | LM image tokens, layer 75 % | 0.815 | 0.822 | 0.948 | 0.950 | 0.590 / 0.624 | 0.997 / 1.000 | 0.779 / 0.705 | 0.478 / 0.475 | 0.794 |
| cardiomegaly | LM image tokens, layer 100 % | 0.864 | 0.835 | 0.966 | 0.953 | 0.616 / 0.624 | 0.847 / 0.955 | 0.821 / 0.713 | 0.498 / 0.505 | 0.794 |
| cardiomegaly | LM question tokens, layer 25 % | 0.861 | 0.862 | 0.963 | 0.961 | 0.715 / 0.716 | 0.718 / 0.786 | 0.782 / 0.798 | 0.476 / 0.472 | 0.794 |
| cardiomegaly | LM question tokens, layer 50 % | 0.863 | 0.861 | 0.963 | 0.961 | 0.699 / 0.674 | 0.837 / 0.763 | 0.714 / 0.747 | 0.542 / 0.484 | 0.794 |
| cardiomegaly | LM question tokens, layer 75 % | 0.831 | 0.833 | 0.953 | 0.951 | 0.640 / 0.632 | 0.913 / 0.122 | 0.739 / 0.632 | 0.509 / 0.502 | 0.794 |
| cardiomegaly | LM question tokens, layer 100 % | 0.848 | 0.824 | 0.959 | 0.953 | 0.632 / 0.558 | 0.685 / 0.918 | 0.640 / 0.688 | 0.510 / 0.500 | 0.794 |
| edema | vision tower (pooled patches) | 0.886 | 0.886 | 0.943 | 0.943 | 0.769 / 0.769 | 0.769 / 0.769 | 0.806 / 0.806 | 0.490 / 0.490 | 0.684 |
| edema | projector (pooled tokens) | 0.878 | 0.878 | 0.940 | 0.940 | 0.778 / 0.778 | 0.668 / 0.668 | 0.796 / 0.796 | 0.488 / 0.488 | 0.684 |
| edema | LM image tokens, layer 25 % | 0.843 | 0.850 | 0.916 | 0.920 | 0.763 / 0.763 | 0.975 / 0.622 | 0.783 / 0.788 | 0.502 / 0.498 | 0.684 |
| edema | LM image tokens, layer 50 % | 0.897 | 0.867 | 0.945 | 0.929 | 0.772 / 0.795 | 0.934 / 0.974 | 0.786 / 0.758 | 0.480 / 0.485 | 0.684 |
| edema | LM image tokens, layer 75 % | 0.868 | 0.877 | 0.931 | 0.937 | 0.746 / 0.786 | 0.468 / 0.607 | 0.746 / 0.803 | 0.478 / 0.477 | 0.684 |
| edema | LM image tokens, layer 100 % | 0.919 | 0.877 | 0.963 | 0.934 | 0.819 / 0.794 | 0.642 / 0.629 | 0.837 / 0.810 | 0.508 / 0.486 | 0.684 |
| edema | LM question tokens, layer 25 % | 0.884 | 0.892 | 0.942 | 0.948 | 0.777 / 0.803 | 0.791 / 0.466 | 0.854 / 0.810 | 0.532 / 0.519 | 0.684 |
| edema | LM question tokens, layer 50 % | 0.913 | 0.876 | 0.957 | 0.943 | 0.794 / 0.761 | 0.712 / 0.981 | 0.862 / 0.767 | 0.501 / 0.517 | 0.684 |
| edema | LM question tokens, layer 75 % | 0.890 | 0.884 | 0.937 | 0.938 | 0.827 / 0.803 | 0.923 / 0.783 | 0.824 / 0.804 | 0.492 / 0.487 | 0.684 |
| edema | LM question tokens, layer 100 % | 0.922 | 0.925 | 0.966 | 0.968 | 0.778 / 0.811 | 0.789 / 0.752 | 0.824 / 0.815 | 0.483 / 0.493 | 0.684 |
| pleural_effusion | vision tower (pooled patches) | 0.893 | 0.893 | 0.959 | 0.959 | 0.744 / 0.744 | 0.856 / 0.856 | 0.830 / 0.830 | 0.534 / 0.534 | 0.744 |
| pleural_effusion | projector (pooled tokens) | 0.851 | 0.851 | 0.940 | 0.940 | 0.726 / 0.726 | 0.479 / 0.479 | 0.732 / 0.732 | 0.532 / 0.532 | 0.744 |
| pleural_effusion | LM image tokens, layer 25 % | 0.911 | 0.894 | 0.967 | 0.962 | 0.771 / 0.749 | 0.355 / 0.433 | 0.755 / 0.755 | 0.519 / 0.519 | 0.744 |
| pleural_effusion | LM image tokens, layer 50 % | 0.851 | 0.872 | 0.933 | 0.946 | 0.783 / 0.755 | 0.879 / 0.340 | 0.820 / 0.727 | 0.495 / 0.516 | 0.744 |
| pleural_effusion | LM image tokens, layer 75 % | 0.837 | 0.880 | 0.929 | 0.953 | 0.777 / 0.765 | 0.897 / 0.999 | 0.798 / 0.843 | 0.527 / 0.519 | 0.744 |
| pleural_effusion | LM image tokens, layer 100 % | 0.902 | 0.885 | 0.962 | 0.956 | 0.733 / 0.671 | 0.730 / 0.707 | 0.815 / 0.821 | 0.515 / 0.514 | 0.744 |
| pleural_effusion | LM question tokens, layer 25 % | 0.890 | 0.884 | 0.960 | 0.958 | 0.739 / 0.738 | 0.750 / 0.668 | 0.787 / 0.760 | 0.527 / 0.527 | 0.744 |
| pleural_effusion | LM question tokens, layer 50 % | 0.895 | 0.817 | 0.956 | 0.919 | 0.794 / 0.699 | 0.786 / 0.640 | 0.837 / 0.688 | 0.522 / 0.520 | 0.744 |
| pleural_effusion | LM question tokens, layer 75 % | 0.835 | 0.859 | 0.909 | 0.930 | 0.716 / 0.733 | 0.629 / 0.925 | 0.776 / 0.787 | 0.497 / 0.534 | 0.744 |
| pleural_effusion | LM question tokens, layer 100 % | 0.944 | 0.939 | 0.980 | 0.979 | 0.772 / 0.755 | 0.707 / 0.597 | 0.866 / 0.794 | 0.522 / 0.527 | 0.744 |
| pneumonia | vision tower (pooled patches) | 0.783 | 0.783 | 0.807 | 0.807 | 0.703 / 0.703 | 0.572 / 0.572 | 0.766 / 0.766 | 0.513 / 0.513 | 0.500 |
| pneumonia | projector (pooled tokens) | 0.787 | 0.787 | 0.810 | 0.810 | 0.734 / 0.734 | 0.512 / 0.512 | 0.750 / 0.750 | 0.509 / 0.509 | 0.500 |
| pneumonia | LM image tokens, layer 25 % | 0.651 | 0.623 | 0.688 | 0.687 | 0.609 / 0.516 | 0.456 / 0.540 | 0.609 / 0.578 | 0.515 / 0.512 | 0.500 |
| pneumonia | LM image tokens, layer 50 % | 0.683 | 0.676 | 0.710 | 0.704 | 0.641 / 0.625 | 0.874 / 0.980 | 0.625 / 0.641 | 0.506 / 0.503 | 0.500 |
| pneumonia | LM image tokens, layer 75 % | 0.715 | 0.693 | 0.740 | 0.734 | 0.594 / 0.672 | 0.812 / 0.966 | 0.594 / 0.641 | 0.476 / 0.496 | 0.500 |
| pneumonia | LM image tokens, layer 100 % | 0.821 | 0.779 | 0.830 | 0.821 | 0.766 / 0.656 | 0.458 / 0.642 | 0.719 / 0.688 | 0.488 / 0.480 | 0.500 |
| pneumonia | LM question tokens, layer 25 % | 0.719 | 0.719 | 0.748 | 0.729 | 0.719 / 0.656 | 0.492 / 0.487 | 0.703 / 0.656 | 0.524 / 0.511 | 0.500 |
| pneumonia | LM question tokens, layer 50 % | 0.810 | 0.770 | 0.837 | 0.790 | 0.703 / 0.625 | 0.486 / 0.761 | 0.703 / 0.672 | 0.507 / 0.530 | 0.500 |
| pneumonia | LM question tokens, layer 75 % | 0.754 | 0.722 | 0.778 | 0.760 | 0.672 / 0.625 | 0.440 / 0.237 | 0.703 / 0.656 | 0.483 / 0.510 | 0.500 |
| pneumonia | LM question tokens, layer 100 % | 0.777 | 0.819 | 0.827 | 0.850 | 0.719 / 0.750 | 0.478 / 0.562 | 0.703 / 0.719 | 0.490 / 0.506 | 0.500 |
| pneumothorax | vision tower (pooled patches) | 0.506 | 0.506 | 0.224 | 0.224 | 0.424 / 0.424 | 0.116 / 0.116 | 0.555 / 0.555 | 0.491 / 0.491 | 0.221 |
| pneumothorax | projector (pooled tokens) | 0.543 | 0.543 | 0.257 | 0.257 | 0.553 / 0.553 | 0.177 / 0.177 | 0.607 / 0.607 | 0.472 / 0.472 | 0.221 |
| pneumothorax | LM image tokens, layer 25 % | 0.493 | 0.508 | 0.222 | 0.227 | 0.406 / 0.463 | 0.000 / 0.000 | 0.564 / 0.564 | 0.479 / 0.484 | 0.221 |
| pneumothorax | LM image tokens, layer 50 % | 0.483 | 0.484 | 0.235 | 0.251 | 0.448 / 0.534 | 0.003 / 0.000 | 0.479 / 0.502 | 0.480 / 0.472 | 0.221 |
| pneumothorax | LM image tokens, layer 75 % | 0.477 | 0.545 | 0.225 | 0.275 | 0.477 / 0.534 | 0.000 / 0.007 | 0.531 / 0.611 | 0.509 / 0.483 | 0.221 |
| pneumothorax | LM image tokens, layer 100 % | 0.567 | 0.584 | 0.292 | 0.317 | 0.491 / 0.596 | 0.046 / 0.294 | 0.549 / 0.587 | 0.493 / 0.479 | 0.221 |
| pneumothorax | LM question tokens, layer 25 % | 0.498 | 0.629 | 0.220 | 0.298 | 0.415 / 0.477 | 0.089 / 0.226 | 0.489 / 0.659 | 0.489 / 0.497 | 0.221 |
| pneumothorax | LM question tokens, layer 50 % | 0.458 | 0.501 | 0.248 | 0.234 | 0.510 / 0.496 | 0.276 / 0.486 | 0.530 / 0.530 | 0.502 / 0.528 | 0.221 |
| pneumothorax | LM question tokens, layer 75 % | 0.447 | 0.587 | 0.214 | 0.297 | 0.463 / 0.519 | 0.068 / 0.005 | 0.464 / 0.611 | 0.470 / 0.510 | 0.221 |
| pneumothorax | LM question tokens, layer 100 % | 0.507 | 0.565 | 0.245 | 0.277 | 0.506 / 0.515 | 0.121 / 0.439 | 0.621 / 0.548 | 0.498 / 0.504 | 0.221 |

### P2 observations the support rule excludes (fewer than 30 rows of a class in the 1,500 training studies)

| observation | train support (pos / neg) | val support (pos / neg) |
|---|---|---|
| atelectasis | 243 / 10 | 66 / 2 |
| consolidation | 26 / 64 | 11 / 19 |
| enlarged_cardiomediastinum | 27 / 20 | 5 / 9 |
| fracture | 33 / 6 | 5 / 2 |
| lung_lesion | 30 / 4 | 17 / 2 |
| lung_opacity | 284 / 22 | 87 / 4 |
| no_finding | 644 / 0 | 212 / 0 |
| pleural_other | 12 / 1 | 2 / 0 |
| support_devices | 276 / 15 | 86 / 7 |

### P3 candidate types from two instruments

| observation | val facts (YES / NO) | probe AUROC on projected tokens: 0 % / 100 % | reliable (val AUROC ≥ 0.7, ≥ 10 / 10 val, ≥ 30 / 30 train): 0 % / 100 % | direct fact QA acc.: 0 % / 100 % | cross-fitted thr.: 0 % / 100 % |
|---|---|---|---|---|---|
| no_finding | 212 (212 / 0) | — / — | None / None | — / — | — / — |
| pleural_effusion | 117 (87 / 30) | 0.851 / 0.851 | True / True | 0.880 / 0.863 | 0.479 / 0.479 |
| edema | 95 (65 / 30) | 0.878 / 0.878 | True / True | 0.737 / 0.747 | 0.668 / 0.668 |
| support_devices | 93 (86 / 7) | 0.811 / 0.811 | False / False | 0.925 / 0.882 | 0.997 / 0.997 |
| lung_opacity | 91 (87 / 4) | 0.862 / 0.862 | False / False | 0.901 / 0.813 | 0.986 / 0.986 |
| cardiomegaly | 73 (58 / 15) | 0.847 / 0.847 | True / True | 0.781 / 0.849 | 0.726 / 0.726 |
| pneumothorax | 68 (15 / 53) | 0.543 / 0.543 | False / False | 0.824 / 0.853 | 0.177 / 0.177 |
| atelectasis | 68 (66 / 2) | 0.780 / 0.780 | False / False | 0.971 / 0.971 | 0.993 / 0.993 |
| pneumonia | 64 (32 / 32) | 0.787 / 0.787 | True / True | 0.719 / 0.688 | 0.512 / 0.512 |
| consolidation | 30 (11 / 19) | 0.909 / 0.909 | False / False | 0.867 / 0.833 | 0.250 / 0.250 |
| lung_lesion | 19 (17 / 2) | 0.588 / 0.588 | False / False | 0.316 / 0.737 | 0.885 / 0.885 |
| enlarged_cardiomediastinum | 14 (5 / 9) | 0.956 / 0.956 | False / False | 0.857 / 1.000 | 0.538 / 0.538 |
| fracture | 7 (5 / 2) | 0.500 / 0.500 | False / False | 0.286 / 0.286 | 0.735 / 0.735 |
| pleural_other | 2 (2 / 0) | — / — | False / False | 0.000 / 0.500 | — / — |

fixed threshold 0.5 (preregistered) — candidate types per observation (0 % / 100 %)

| observation | decided & decodable (expression unknown) | utilization_failure cand. | acquisition_failure cand. | unk: conflicting_measurements | unk: unreliable_probe | unk: instrument_missing:decision |
|---|---|---|---|---|---|---|
| no_finding | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| pleural_effusion | 90 / 91 | 6 / 5 | 8 / 11 | 13 / 10 | 0 / 0 | 0 / 0 |
| edema | 57 / 60 | 22 / 19 | 3 / 5 | 13 / 11 | 0 / 0 | 0 / 0 |
| support_devices | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 93 / 93 | 0 / 0 |
| lung_opacity | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 91 / 91 | 0 / 0 |
| cardiomegaly | 50 / 55 | 8 / 3 | 8 / 8 | 7 / 7 | 0 / 0 | 0 / 0 |
| pneumothorax | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 68 / 68 | 0 / 0 |
| atelectasis | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 68 / 68 | 0 / 0 |
| pneumonia | 41 / 39 | 6 / 8 | 12 / 12 | 5 / 5 | 0 / 0 | 0 / 0 |
| consolidation | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 30 / 30 | 0 / 0 |
| lung_lesion | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 19 / 19 | 0 / 0 |
| enlarged_cardiomediastinum | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 14 / 14 | 0 / 0 |
| fracture | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 7 / 7 | 0 / 0 |
| pleural_other | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 2 / 2 | 0 / 0 |
| **all observations** | **238 / 245** | **42 / 35** | **31 / 36** | **38 / 33** | **392 / 392** | **0 / 0** |

cross-fitted threshold (supplementary) — candidate types per observation (0 % / 100 %)

| observation | decided & decodable (expression unknown) | utilization_failure cand. | acquisition_failure cand. | unk: conflicting_measurements | unk: unreliable_probe | unk: instrument_missing:decision |
|---|---|---|---|---|---|---|
| no_finding | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| pleural_effusion | 91 / 92 | 6 / 5 | 8 / 11 | 12 / 9 | 0 / 0 | 0 / 0 |
| edema | 58 / 61 | 21 / 18 | 4 / 6 | 12 / 10 | 0 / 0 | 0 / 0 |
| support_devices | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 93 / 93 | 0 / 0 |
| lung_opacity | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 91 / 91 | 0 / 0 |
| cardiomegaly | 51 / 55 | 7 / 3 | 9 / 8 | 6 / 7 | 0 / 0 | 0 / 0 |
| pneumothorax | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 68 / 68 | 0 / 0 |
| atelectasis | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 68 / 68 | 0 / 0 |
| pneumonia | 41 / 40 | 7 / 8 | 11 / 12 | 5 / 4 | 0 / 0 | 0 / 0 |
| consolidation | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 30 / 30 | 0 / 0 |
| lung_lesion | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 19 / 19 | 0 / 0 |
| enlarged_cardiomediastinum | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 14 / 14 | 0 / 0 |
| fracture | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 7 / 7 | 0 / 0 |
| pleural_other | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| **all observations** | **241 / 248** | **41 / 34** | **32 / 37** | **35 / 30** | **390 / 390** | **0 / 0** |

## 6. Reading

**What the visual representations encode (validation, linear probes).** Before
any training, the frozen SigLIP tower already carries linearly decodable
information on four observations — cardiomegaly 0.84, edema 0.89, pleural
effusion 0.89, pneumonia 0.78 (AUROC; shuffled labels 0.47–0.53) — and so
does the projector output (0.85, 0.88, 0.85, 0.79). Inside the language model
the image-token features of layers 25–100 % stay in the same range
(cardiomegaly 0.81–0.86, edema 0.84–0.92, pleural effusion 0.84–0.91,
pneumonia 0.65–0.82; the early layers carry less of pneumonia). Pneumothorax
is not linearly decodable from any feature at either checkpoint (0.45–0.63)
although its support is adequate (77 positive and 153 explicit-negative
training studies). The nine observations in P2 cannot be probed at all: five
of them would separate the classes numerically on the projector (support
devices 0.81, atelectasis 0.78, lung opacity 0.86, consolidation 0.91,
enlarged cardiomediastinum 0.96) with too few rows of one class (at most 22
explicit negatives, or 26 positives for consolidation), so they are reported
as Unknown, not as evidence.
At the fixed 0.5 threshold the probes of the four decodable observations are
majority-biased — balanced accuracy 0.52–0.83 at the two checkpoints, below
the AUROC of the same scores (0.62–0.94); the cross-fitted thresholds range
from 0.12 to 1.0 across layers and the balanced accuracy at them from 0.58
to 0.87. The label is in the representation; a calibrated decision is not.

**What one epoch of report SFT changes in the representations.** Nothing on
the frozen path (§3: identical features, identical probes). In the language
model, over the 16 layer × observation cells of the four decodable
observations, the validation AUROC moves by −0.042 to +0.044 for the
image-token features (mean −0.010; 6 up, 10 down) and by −0.079 to +0.042
for the question-token features (mean −0.009; 6 up, 9 down, 1 unchanged).
No layer gains consistently. The last-layer image tokens lose 0.02–0.04 for
cardiomegaly (0.864 → 0.835), edema (0.919 → 0.877), pneumonia (0.821 →
0.779) and pleural effusion (0.902 → 0.885); the question tokens at 50 %
lose 0.08 for pleural effusion (0.895 → 0.817) while their last layer keeps
0.94. For pneumothorax the later layers move off chance (image tokens at
75 %: 0.477 → 0.545; question tokens at 25 %: 0.498 → 0.629) without
reaching the reliability bar. By this instrument the epoch did not make the
image-token representation carry more of the four observations'
report-derived labels.

**Candidate types from two instruments (fixed 0.5 threshold; cross-fitted in
brackets).** Over the 349 facts of the four reliably probed observations:

| type | 0 % | 100 % |
|---|---|---|
| decided and decodable (both instruments right; expression Unknown) | 238 [241] | 245 [248] |
| utilization-failure candidate (probe right, answer wrong) | 42 [41] | 35 [34] |
| acquisition-failure candidate (both wrong) | 31 [32] | 36 [37] |
| conflicting measurements (probe wrong, answer right) | 38 [35] | 33 [30] |

The probe side of every type is the same at both checkpoints, so all movement
comes from the direct answers: cardiomegaly's accuracy rises from 0.78 to
0.85 and its utilization candidates fall from 8 to 3; lung opacity (0.90 →
0.81) and support devices (0.93 → 0.88) fall where no reliable probe exists.
At the end of the epoch 10 % of the 349 facts (35) are utilization-failure
candidates and 10 % (36) acquisition-failure candidates. The other 604 of the
953 monitoring facts (63 %) remain Unknown for lack of a reliable probe, and
expression failures are Unknown for every fact.

**What this does not show.** Both instruments read the same report-derived
reference: "probe right, answer wrong" is a disagreement between two uses of
one reference, not a proven failure to use what is seen. A probe that decodes
a label from pooled features does not show that the model attends to the
right image region, nor that the reference is true on the image. The types
are candidates, their counts are an order of magnitude below what a state ×
supervision analysis would need (`docs/phase3a_statistical_feasibility.md`
§8), and one seed cannot separate any of these movements from noise.

## 7. Limits

* One seed, one epoch, 13.8 % of the training split; the adapter changes only
  the language model, so any change in vision or projector features would be
  a defect (it is not: §3).
* The probe labels are report-derived; a probe can only learn what the
  reports state, including their errors and their non-visual statements.
* Explicit negatives are scarce: nine of fourteen observations fail the
  support rule, so "decodable" is established for five observations only and
  candidate types for four.
* The two instruments (probe, direct answer) share the same reference labels,
  so "probe right / answer wrong" is a disagreement between two uses of one
  reference, not a proven failure of the model.
* Expression failures (the fact is known but the report does not state it)
  need the unaudited report parser and are left **Unknown** throughout.
