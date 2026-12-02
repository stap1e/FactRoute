# Phase 3A preregistration — B1 baseline calibration pilot (PILOT_ONLY)

Written on 2026-12-02 BEFORE the B1 training run started, after the tooling
was committed and the subsets, the evaluation sheet and the bounded benchmarks
existed. Its purpose is calibration, not method selection. Nothing in it is
evidence for H0–H6. Anything changed after launch is recorded in §12 with a
time stamp; the body is not edited.

Status labels used in Phase 3A reports: IMPLEMENTED / ENGINEERING_VERIFIED /
PILOT_OBSERVED / NOT_MEASURED / BLOCKED / NOT_SUPPORTED_BY_CURRENT_EVIDENCE.

## 1. Code

| item | value |
|---|---|
| Phase 2 freeze commit | `a3b0c27213f802d9274bdda677b7a21cd71d8f34` |
| Phase 3A tooling | `8da13dd1e74c1a3466e3249781a462d65dfb06da` (subsets, frozen-subset training, fixed sheets, result cache, evaluation driver), `506c910b…` and `56fa828b…` (subset audit fixes), `674569a0f09f098c8cf5ac2eaa5fe3e871484cc1` (subset-aware feature extraction) |
| this document | committed before launch; every Phase 3A run must record that commit, whose code tree equals `674569a` |
| tests on the code tree | 237 passed / 0 failed (CPU + tokenizer 235, GPU 2) |
| pushed | nothing is pushed |

`run_meta.json` of every run records `git_commit`; a value ending in `-dirty`
means the tree was not clean and is reported as such.

## 2. Data

All subsets come from the official MIMIC-CXR splits of the processed
manifest; no new split is created; the test split is never read.

| manifest | split | studies | patients | SHA-256 |
|---|---|---|---|---|
| processed `train.jsonl` | train | 145,471 | 58,595 | `5c724206f64be564e3840244a69a9c97a3e3cd61f5d0f1afbd80fae72ae3cb45` |
| processed `val.jsonl` | val | 1,151 | 448 | `d411a721e05e8a631a5a591c60f62426953b47a1d4082ef9a35982e70a3b91e0` |
| **pilot training** `pilot_train_20k_seed2026.jsonl` | train | 20,000 | 8,094 | `7cc29c0065b9a1f7393d64a0e30a9831a4524990ea1fb160fdbce8d0f943cda1` |
| **validation monitoring** `val_monitor_500_seed2026.jsonl` | val | 500 | 201 | `07395c24eb37b302362108c15367c1eb6ebb0b9aa11a4ac157027c168a00c113` |
| **M3 feature subset (train)** `m3_train_1500_from_pilot_seed2026.jsonl` | train (inside the pilot) | 1,500 | 583 | `28168bf221e6c53f348d6fc0858017f96d1ba4e77c40e273b46e48421957d0d4` |
| **M3 feature subset (val)** = the validation monitoring manifest | val | 500 | 201 | `07395c24…` (above) |
| **evaluation sheet** `mimic_cxr_val_sheet.json` (all val studies with ≥ 1 label) | val | 1,131 rows-bearing of 1,151; 5,170 rows; 12,376 questions; 323 matched pairs | — | `ba794c35d97c799c79f8182e1875fa04982255ef1af2b65795163166215ee601` |

**Selection rule** (`factroute/data/subsets.py`): unit = patient; every
eligible study of a selected patient is included; patients ordered by
`sha256("2026:<patient_id>")`; taken in that order while they fit the target;
the residual is filled with whole patients from the rest of the order (fewest
patients). Eligible = non-empty findings text and every listed image file
exists (no study of the train or val split was excluded by this rule). The
pilot took 8,093 patients in order (19,971 studies) plus one patient with 29
studies. No validation or test quantity entered a training subset. The audit
of every subset against its full split is in `docs/phase3a_manifest_audit.md`.

**Label semantics** (unchanged from Phase 2): positive = labeler `1.0`;
explicit negative = explicit `0.0` from the official CheXpert table; uncertain
= `-1.0`; unknown = blank cell. A stored `0.0` without an explicit source is
never a negative. Eligible facts have reference answer YES or NO (definite);
UNCERTAIN-referenced facts are kept apart (§7).

## 3. Model

| item | value |
|---|---|
| identifier | MedGemma 1.5 4B IT (`Gemma3ForConditionalGeneration`), local directory, nothing downloaded |
| `config.json` sha1 | `e7fd455ed9ac13bd` |
| weights | `model-00001-of-00002.safetensors` sha256 `5e4c75b0…` (4,961,251,752 bytes), `model-00002-of-00002.safetensors` sha256 `958e39df…` (3,639,026,128 bytes); full hashes in `<outputs_root>/phase3a/model_files_sha256.json` |
| adaptation | LoRA setting A: language-model layers only (vision tower and projector frozen), r 16, α 32, dropout 0.05; 29,802,496 trainable of 4,329,881,968 parameters |
| dtype / attention | bf16, sdpa |

## 4. Training (one run)

| item | value |
|---|---|
| objective | original B1 report SFT: token cross-entropy on the findings section; no auxiliary loss |
| instances | one per study: the frontal image + `REPORT_INSTRUCTION` → findings; `sft_max_length` 896 |
| optimizer | AdamW, lr 1e-4, betas (0.9, 0.999), eps 1e-8, weight decay 0.01 (`factroute/training/trainer.py::build_optimizer`) |
| batch | 1 per micro-step × gradient accumulation 16 (effective 16); each instance's loss = mean CE over its supervised tokens; a step averages 16 instance losses |
| steps | 20,000 instances → **1,250 optimizer steps**, exactly **one epoch**, no partial window |
| schedule | cosine with linear warmup of 5 % = 62 steps; the multiplier of the first step is 0 (that step does not move the weights); final multiplier 0 |
| clipping | max grad norm 1.0 |
| seed | 2026 (data order = `randperm` seeded by `seed·1,000,003 + epoch`) |
| checkpoints | 0 % = pretrained model (no adapter); adapter-only snapshots at steps **313** (25.0 %), **625** (50 %), **938** (75.0 %), **1250** (100 %; also `ckpt_final`) — halves rounded up to the next optimizer-step boundary |
| primary endpoint | the fixed final checkpoint, step 1250. No checkpoint is selected on any evaluation |
| not allowed | a second epoch; extending this run; any hyper-parameter change after launch |
| config | `configs/pilot/b1_pilot20k.yaml` (`epochs: 1`, `snapshot_steps: [313, 625, 938, 1250]`) |
| command | `CUDA_VISIBLE_DEVICES=<idle> python scripts/train.py -c configs/pilot/b1_pilot20k.yaml --studies-file <outputs_root>/phase3a/manifests/pilot_train_20k_seed2026.jsonl` |

Monitored and reported (`docs/phase3a_training_report.md`): per-step training
loss, learning rate, gradient norm; trainable parameter count; supervised
token count and image count per step and in total; instances per stream;
peak GPU memory; wall-clock time and throughput (instances and steps per
second); failed or skipped batches (the loop has no skip path); numerical
stability (non-finite loss ends the run; non-finite gradient norms counted).

## 5. Evaluation

**Split use.** Validation split only. The tools refuse the test split.

**Prompts (exact).**
* Report generation / report loss: `You are a radiologist. Write the findings
  section of a chest X-ray report for the provided image(s).`
* Fact QA: `Based only on the supplied radiograph, ` + question + ` Answer
  with exactly one word: YES, NO, or UNCERTAIN.`; e.g. `… is pulmonary edema
  visible? …`. Candidates: `YES`, `NO`, `UNCERTAIN`.

**Candidate scoring.** Conditional sequence log-likelihood of each whole
candidate answer (`MedGemmaBackbone.score_questions`); one question per
forward (bf16 forwards are not batch-invariant); `probabilities` = softmax of
the three totals; `answer` = argmax. Scoring batch 12.

**Decoding.** Greedy (`do_sample` false, `num_beams` 1), `max_new_tokens`
256, eos `[1, 106]`, batch 4 (bf16 greedy decoding is not batch-invariant, so
the batch size is part of the cached key).

**Clinical agreement.** CheXbert (`stanford/chexbert/chexbert.pth`,
`bert-base-uncased`) labels the generated and the reference report; macro and
micro F1 over the five main observations (enlarged cardiomediastinum,
cardiomegaly, edema, consolidation, pleural effusion) on the positive class.

**Sheet and conditions** (built once, hash `ba794c35…`; every checkpoint is
scored against the same rows, images — pixel fingerprints re-verified on load
— questions and reference answers):

| condition | input | limitation |
|---|---|---|
| `correct_image` | the study's own frontal image | reference labels are report-derived |
| `no_image` | the question without any image | out-of-distribution format |
| `neutral_image` (constant image) | a black 896 × 896 frame | out-of-distribution image |
| `random_image` (fixed random) | an image of another val patient, fixed by `sha256`-seeded draw per study | in-distribution but unmatched (view, patient, findings) |
| `matched_opposite_image` | the study's matched pair partner for one target observation (explicit positive vs explicit negative, same view, closest non-target profile), fixed pairs | observational match, not a causal counterfactual |

**Where each checkpoint is evaluated.**

| checkpoint | fact scoring (5 conditions) | report loss | generation + CheXbert |
|---|---|---|---|
| 0 % (pretrained) | all 1,131 label-bearing val studies (endpoint) | all | all 1,151 studies |
| 25 / 50 / 75 % | monitoring subset (500 studies) | monitoring subset | monitoring subset |
| 100 % (step 1250) | all val (endpoint) | all | all 1,151 studies |

The monitoring-subset rows at 0 % and 100 % are read from the endpoint runs
(same sheet), so no separate run is needed. Monitoring rows in the subset:
≈ 2,250 of the 5,170 sheet rows.

**Caching.** Every component is written once under
`<outputs_root>/cache/phase3a/` under the SHA-256 of its complete key (sheet
hash, study filter, checkpoint identity = base config hash + adapter hash,
preprocessing, parameters, library versions); an entry is read only when its
stored key equals the requested one.

**Three kinds of statement, kept apart in every report.**
1. Report-derived correctness — agreement of an answer or a generated report
   with the reference report / labeler labels.
2. Evidence availability — whether the model's input contains the evidence a
   statement needs (M0 conditions, M3 instruments).
3. Independently established image truth — **UNAVAILABLE**: no independent
   visual label source exists on the host, so independently verified visual
   hallucination reduction stays NOT_MEASURED.

## 6. Metrics

Primary, at the endpoint (step 1250 vs step 0, all val, paired by study /
fact), each with per-observation values, positive and explicit-negative
strata, macro (mean over observations with support) and micro (pooled)
summaries:

| id | metric | definition |
|---|---|---|
| M1 | report agreement | CheXbert macro-F1 and micro-F1 of generated vs reference reports; NLG (BLEU-4, ROUGE-L, METEOR, CIDEr) reported alongside |
| M2 | fact QA | accuracy over definite facts (reference YES / NO) under `correct_image`; recall per reference class; majority rate; answer rates |
| M3 | visual contribution | for control c ∈ {no_image, neutral_image, random_image}: `V_c = A − B_c`, `A` = mean log p(reference answer | correct image), `B_c` = mean log p(reference answer | control c), same facts |
| M4 | target-specific sensitivity | mean over matched pairs of p(YES | positive image) − p(YES | negative image) |
| M5 | non-target disturbance | mean |p(YES | correct) − p(YES | control)| over non-target observations whose label is known and unchanged between the two images (no-image / neutral: the study's own definite facts; random: facts definite in both studies) |
| M6 | gain decomposition (§9 of the task) | ΔA = ΔB_c + ΔV_c between checkpoints, per control |

Secondary: the same at 25 / 50 / 75 % on the monitoring subset; report length
(words, length ratio), abstention rate, positive omission rate; calibration of
the fact answers (ECE / Brier of p(reference answer), mean confidence);
hallucination taxonomy counts (rule-parsed against the reference — an
unaudited instrument, reported as such); teacher-forced reference loss; the
M3 probe chain (§10); the H3 feasibility inputs (§11).

## 7. Missing labels and populations

* Unknown cells (blank labeler cell) are never asked and never scored.
* Ambiguous stored zeros are never negatives (§2).
* The primary fact population is the **definite** facts: reference YES or NO.
  Facts whose reference is UNCERTAIN are reported in a separate block and
  never merged into an accuracy, a contribution or a difference.
* Differences between checkpoints are computed on the SAME facts: a fact
  enters a difference only if it is scored at both checkpoints (identical by
  construction of the sheet; asserted in the analysis).
* Number of facts and unique patients is reported with every aggregate.

## 8. Statistics

* Single training seed (2026): training-seed variance is NOT_MEASURED and no
  claim of the form "SFT does / does not X" is made.
* Patient-clustered bootstrap: resample patients with replacement, 2,000
  draws, seed 2026; 95 % percentile intervals for every metric and for every
  paired difference (same facts / studies at both checkpoints). Studies of one
  patient are never split by a resample.
* Proportions additionally with Wilson intervals. No p-values are used to
  declare success; effect sizes with intervals are reported.
* Monitoring-subset results (25–75 %) carry wider intervals than endpoints
  and are labelled as such.

## 9. Compute budget and priority order

| item | estimate (measured where stated) |
|---|---|
| training | 0.62 s per instance (Phase-2 logs) → ≈ 3.5–4 GPU-h; budget ≤ 5 GPU-h |
| endpoint evaluation, each | benchmark on 16 studies: scoring 0.27 s per question (12,376 questions ≈ 0.95 GPU-h), report loss 0.22 s/study, generation 1.52 s/study, CheXbert 0.11 s/study → ≈ 1.8 GPU-h; two endpoints ≈ 3.6 GPU-h |
| monitoring, each of 3 checkpoints | ≈ 500 × 5.5 s ≈ 0.8 GPU-h → ≈ 2.4 GPU-h |
| M3 features (1,500 + 500 studies, all instruments, 2 checkpoints) | benchmark 5.0 s per study at 128 new tokens; ≈ 6 s at 256 → ≈ 6.6 GPU-h |
| total evaluation | ≈ 12.6 GPU-h; budget ≤ 20 GPU-h |
| GPUs | one process per card; at most two genuinely idle cards at a time; cards in use by other projects are never chosen |

If the complete protocol would exceed the budget, components are dropped from
the bottom of this list and reported as incomplete: **P1** sheet scoring at
all five checkpoints; **P2** endpoint generation + CheXbert; **P3**
monitoring-subset generation; **P4** report loss; **P5** M3 representations +
direct fact QA + probes, including the frozen-weight verification; **P6** M3
generated-report fact predictions.

## 10. M3 measurement chain (initial vs final checkpoint)

* Studies: `m3_train_1500_from_pilot_seed2026` (train features) and
  `val_monitor_500_seed2026` (validation features), the same for both
  checkpoints. Checkpoints: pretrained model and step 1250.
* Instruments per study: vision (mean-pooled patches), projector (mean-pooled
  tokens), LM image-token hidden states at 25 / 50 / 75 / 100 % depth (layers
  9 / 17 / 26 / 34), LM question-token hidden states at the same depths for
  each definite-labelled observation, direct fact QA (candidate scoring),
  generated report → rule-parsed fact codes (unaudited).
* Probes: logistic regression on each feature × observation, fitted on the
  TRAIN features only. Regularisation C ∈ {0.01, 0.1, 1, 10} chosen by
  patient-grouped 5-fold cross-validation inside the train features (never on
  validation). Decision threshold fixed at 0.5; no calibration model is
  fitted — raw-score calibration (ECE, Brier) is reported, plus a
  cross-fitted train estimate. Validation features are scored once with the
  chosen probe. Nothing fitted on validation is reported as validation
  performance.
* Support rule: an observation is probed only if the train features hold ≥ 30
  positive and ≥ 30 explicit-negative studies and the validation features
  ≥ 10 of each; otherwise it is reported as not trainable, with its counts.
  Expected to qualify: cardiomegaly, edema, pleural_effusion, pneumonia,
  pneumothorax.
* Controls: majority class, class prior, shuffled-label probe (20
  permutations), the model's direct fact answer, report-derived statements.
  Per-class support and every undefined metric are reported.
* Frozen-path verification: SHA-256 over the vision-tower and projector
  parameter tensors is computed at both checkpoints and must be identical;
  vision / projector features of the same studies must agree between the two
  extractions up to a documented tolerance (measured maximum absolute
  difference; expected 0 up to bf16 kernel nondeterminism). A violation is
  investigated before any interpretation.
* Failure-state candidates (acquisition / utilization / expression) are
  assigned only where the required instruments exist and are reliable;
  the rule parser is never the sole basis; otherwise the state is Unknown.

## 11. H3 statistical feasibility (planning parameters, not evidence)

* Measured from the B0 endpoint: baseline error prevalence overall and per
  observation; numbers of initially correct and initially incorrect definite
  facts; unknown-state proportion (unknown cells; UNCERTAIN-referenced facts;
  UNCERTAIN answers); within-patient intra-class correlation of correctness;
  effective sample size.
* Planning parameters: smallest effect size of interest = absolute
  repair-rate difference **0.10**; power 80 % (minimum) and 90 % (sensitivity);
  family-wise α = 0.05 for the planned confirmatory family.
* Not available from one B1 pilot (cross-arm repair correlation ρ, candidate
  failure-state support): handled by sensitivity analysis over stated
  assumptions (ρ ∈ {0, 0.3, 0.5, 0.7}), never by invented measurements.
* The same fact under several arms is never counted as independent samples.
* Fallback rule if the validation population cannot support the state ×
  supervision interaction analysis: no M4 training, no lowered threshold, no
  test split, no router; recommend one of (1) a separately authorized
  patient-disjoint mechanism cohort, (2) a scientifically justified reduction
  of the failure-state taxonomy, (3) an overall supervision-effect analysis
  without a selective-repair claim, (4) prioritising H0 and H5 over the full
  routing method.

## 12. Addenda (after launch)

**A1 — 2026-12-02 10:03 UTC: the B0 endpoint evaluation failed at its CheXbert step; labeler fixed before any post-training evaluation (fix `c6c4fd9`).**

The first B0 run (card 1, 08:25:46–10:03:03, commit `70ebb78`) completed
fact scoring (12,376 records, 3,512 s), the teacher-forced report loss
(1,131 studies) and report generation (1,131 studies), then aborted with
CUDA out of memory inside `CheXbertLabeler.label`: the wrapper passed all
1,131 generated reports to the vendored model in one padded batch (one
activation of 4.82 GiB next to the evaluated model). The 16-study cost
benchmark could not show this; no process of another project was involved.

* Nothing was recomputed: the three finished components are in the result
  cache under their full keys (score `802ee38c…`, report_loss `503ca191…`,
  generate `19b95141…`) and are reused unchanged.
* Fix `c6c4fd9`: `CheXbertLabeler.label` chunks the forward (32 reports per
  forward; `--batch-label`); the batch size is part of the clinical cache
  key; the vendored model file is unchanged. Padding is masked, so the
  statuses do not depend on the chunking — checked by a GPU test on real
  reports (`tests/test_clinical_metrics_gpu.py`) and on the 1,131 generated
  and 1,131 reference reports of the B0 run
  (`scripts/phase3a_verify_label_batches.py` →
  `phase3a/metrics/chexbert_label_batch_invariance.json`).
* The B0 endpoint is completed by re-running the identical command: the
  cached components are read and only CheXbert is computed. Its summary
  therefore combines two commits (score / loss / generation at `70ebb78`,
  CheXbert at `c6c4fd9`); between them the scoring path differs only by the
  additive `MedGemmaBackbone.frozen_path_digest`, which the evaluation
  driver never calls.
* All post-training evaluations run on `c6c4fd9`. Cost: the failed attempt
  used 1.62 GPU-h, every result of which is kept; the re-run needs about
  0.05 GPU-h.
* No CheXbert number existed before the fix; the cost benchmark labelled
  16 reports in one batch and is not evidence.

**A2 — 2026-12-02 13:40 UTC: instrument checks completed.**

* GPU suite at `0dd61be`: 3 passed (model forward, LoRA round trip, label-batch
  invariance of CheXbert on real reports).
* `scripts/phase3a_verify_label_batches.py` on the actual B0 reports: 0 of
  15,834 × 14 statuses differ between one whole-set batch and chunks of
  8 / 16 / 32 / 64 / 128 (generated and reference reports).
* B0 (pretrained, no adapter) versus a fresh step-0 LoRA adapter reloaded
  through the trained-checkpoint path, 16 studies at `a76125a`
  (`scripts/phase3a_verify_b0_b1_consistency.py`): **ENGINEERING_VERIFIED** —
  identical frozen-path SHA-256, tokenizer and preprocessing; candidate
  log-probabilities, report losses and 8 of 8 greedy generations identical
  (max |Δ| = 0.0 on 214 records); a fresh B0 run reproduces the cached
  `step0000` records exactly. The 0 % baseline and the trained checkpoints
  therefore sit on one evaluation path.
* The first attempt of that check (card 2, 11:42 UTC) crashed on a wrong
  collator argument in its script; fixed in `a76125a`, re-run on card 1.

**A3 — 2026-12-02 13:40 UTC: runs execute from a pinned worktree.** From
11:41 UTC on, another process was editing and committing in the shared
working tree. To keep every run on a clean revision, all GPU runs since then
execute from a detached git worktree
(`<outputs_root>/phase3a/code/phase3a_runs`: `0dd61be` for the test suite, the
first consistency attempt and the label-batch check; the B0 re-run started at
`0dd61be` at 11:44:13 UTC and ended at `a76125a` at 11:45:03 UTC — the worktree
was re-pinned at 11:44:40, and the two revisions differ only by the consistency
script's collator argument, which the evaluation path does not use; `a76125a`
for the evaluations of steps 313 and 625 and the starts of step 938 and of the
final-checkpoint extraction; `2fba5a9` from 13:29 UTC for the ends of step 938,
step 1,250 and the final-checkpoint extraction and for the two same-batch
generation runs; sentence corrected in A6). Between these
revisions only analysis scripts, tests, docs and two helpers the evaluation
and extraction paths do not call were changed (`git diff` per step in the
reports). The pretrained-model feature extraction (10:03–13:21 UTC) ran from
the shared tree: launched clean at `be12038`, its end-of-run label is
`0ff8f07` (HEAD there when the cache was written, clean); its extraction path
is byte-identical between the two.

**A4 — 2026-12-02 13:40 UTC: supplementary cross-fitted decision threshold
for the probes (§10 said "fixed at 0.5").** The first step-0 probe outputs
showed the fixed 0.5 rule to be majority-biased: on the projected image
representation, cardiomegaly reaches AUROC 0.85 while all 73 validation facts
are decided positive, so every explicit negative counts as "probe wrong" and
the candidate-state typing inherits the class imbalance. Added in `2fba5a9`
and reported next to the fixed rule: a threshold cross-fitted inside the
training rows (Youden's J on patient-grouped out-of-fold training scores,
plateau cut at its middle). Validation is still scored once; C selection,
features and support rule are unchanged; the candidate-state typing is given
under both rules. The fixed-threshold results remain the preregistered
primary; the decision was taken after seeing step-0 outputs of the
pretrained model and before the step-1250 cache existed.

**A5 — 2026-12-02 16:30 UTC: post-hoc descriptive block on the concentration of the
generated reports.** After the final endpoint evaluations had been inspected, the
100 % outputs showed two things that the preregistered report metrics do not
name: many identical short "normal" reports, and outputs that stop after the
examination header. `scripts/phase3a_analyze.py` therefore adds a block
`report.concentration` (status `POST_HOC_DESCRIPTIVE`) to every report block:
the number of distinct outputs, the share of the most frequent and of the three
most frequent outputs, the share mentioning "lungs are clear", the number and
share of header-only outputs (rule: starts with Portable / AP / PA and ends
with "`<clock time>` is submitted.") by view position, and what the reference
reports of those studies state (definite facts of the evaluation sheet). The
block was not preregistered; it is descriptive, it does not use the rule
parser, and no decision in the final report depends on it. One unit test was
added; the analysis is re-run from the commit that holds it.

**A6 — 2026-12-02 16:45 UTC: analysis additions made after launch, recorded
together.** Five changes to the analysis were made after the first evaluation
results existed and are not in §5–§6. None removes or alters a preregistered
metric; each is labelled a supplement or descriptive in the outputs.

* *Same-batch generation for the monitoring population* (`790965f`, 09:07
  UTC, decided before any post-training evaluation ran; two extra
  generation + CheXbert runs, 0.48 GPU-h). §5 said the monitoring-subset
  reports at 0 % and 100 % would be read from the endpoint runs. Because
  bf16 greedy decoding is not batch-invariant and the endpoint batches
  contain non-monitoring studies, the paired report contrasts on the
  monitoring subset use dedicated runs whose decoding batches are identical
  at every checkpoint. The endpoint report contrast (M1) is unaffected.
* *Probability-unit supplement* (`8cc93ac`): A, B, V and their contrasts
  also as mean probabilities of the reference answer, after the first
  monitoring results showed that V_t in nats falls with the answer
  sharpness. Descriptive.
* *Accuracy-based image advantage* (`7cbcb06`): accuracy with the correct
  image minus accuracy under the control, per checkpoint and per contrast;
  free of answer sharpness. Supplement.
* *Abstention split* (`0ff8f07`): the preregistered abstention rate split
  into "shorter than 10 words" and "no rule-parsable condition mention",
  because it mixes a bare examination header with a normal report.
  Descriptive.
* *Post-hoc checks around the header-only outputs* (`9abf946`): the CheXbert
  differences of a report contrast also as point estimates without the
  studies whose output stops after the examination header in either
  checkpoint. Descriptive.
* *Superseded analysis run*: an execution at `6ea1a95` wrote the
  per-checkpoint blocks of the last checkpoint only (a regression introduced
  with A5's block). Fixed in `9abf946` with a regression test; no reported
  number comes from it. The sentence of A3 on the B0 re-run's revision is
  corrected above to what the run's own `summary.json` records.
* *Superseded states file*: the first candidate-type file of the pretrained
  model (`step0000_states.json`) was written while the tree carried the
  uncommitted change that became `73be2af` (`43be5c7-dirty`); it is kept
  under a `_superseded` name and the file is re-created from the clean
  revision before any number is taken from it.
