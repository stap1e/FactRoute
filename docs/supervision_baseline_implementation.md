# Supervision baselines — implementation status (B0–B7, task D)

Scope: what each baseline is, its data contract, its loss and gradient path,
and what was actually executed. Three status levels are kept apart:
implementation, unit tests (CPU stand-ins), real-model checks.

Status vocabulary: IMPLEMENTED / PASS / FAILED / NOT_RUN / BLOCKED /
PENDING_APPROVAL. Smoke numbers are pipeline evidence, not scientific results.

## 1. Status table

| id | what it is now | config | unit tests | real-model isolated check | bounded training | scientific status |
|---|---|---|---|---|---|---|
| B0 | frozen zero-shot generation | `b0_zero_shot.yaml`, `b0_zero_shot_iu.yaml` | inherited | earlier smoke (2026-11-25) | n/a | NOT evaluated beyond smoke |
| B1 | report SFT, LoRA setting A | `b1_report_sft.yaml` | PASS (inherited, unchanged pipeline) | PASS | PASS (16-study overfit: 3.311 → 0.338) | PENDING_APPROVAL |
| B2 | report SFT + **generative** fact QA interleaved | `b2_report_fact.yaml` | PASS | PASS | PASS (96 steps + resume) | PENDING_APPROVAL |
| B3 | report SFT + shared-backbone image–fact alignment | `b3_report_align.yaml` | PASS | PASS (`align` stream) | PASS (16 studies, 3 steps) | PENDING_APPROVAL |
| B4 | report SFT + generative verification | `b4_report_verify.yaml` | PASS | PASS (B4-specific check) | PASS (96 steps) | PENDING_APPROVAL |
| B5 | fixed-weight multitask (report + fact QA + verify + align) | `b5_multitask.yaml` | PASS | PASS (every stream) | PASS (24 studies, 11 steps, 4 streams) | PENDING_APPROVAL |
| B6 | text-only report generation (language-prior control) | `b6_text_only.yaml` | PASS | PASS | PASS (48 steps, text-only eval) | control, not an upper bound |
| B7 | fact QA only | `b7_fact_only.yaml` | PASS | PASS | PASS (48 steps, sequence-scored eval) | PENDING_APPROVAL |

B1's verified single-task behaviour was not replaced: the same `Trainer` and
`TaskCollator` run every token-level stream.

## 2. Label semantics every baseline relies on

Task A (`docs/fact_label_semantics_audit.md`): a target exists only for a
supervision-eligible cell. YES needs a positive label, NO an **explicit**
negative (MIMIC: the official CheXpert table's negated mention), UNCERTAIN a
hedged mention. Stored `0.0` is never a negative on its own; unlabelled,
merged-zero and conflicting cells are masked, never relabelled. IU X-ray has
no explicit-negative source, hence no NO target there.

## 3. Standardized fact question

One question per observation, shared by training (B2/B7), the M0 scoring and
the probe prompts (`pair_builder.fact_question`):
"Based only on the supplied radiograph, is a pleural effusion visible? Answer
with exactly one word: YES, NO, or UNCERTAIN." A question names the option
words and nothing about the study.

## 4. B2 — generative fact QA, interleaved

* **Contract**: instance = image(s) + question → answer word; task
  `fact_prediction`; target = the answer as a language-model token target.
* **Sampler** (`data.fact_qa.interleave`): every report instance is kept and
  `fact_qa.per_report` QA instances per report are added — class-balanced over
  YES / NO / UNCERTAIN as far as eligible labels allow (water-filling quotas),
  capped at `max_per_study` per study, drawn from the seed, independent of the
  input order. Exposure is written to `run_meta.json`
  (`exposure`, `fact_qa_sampling`).
* **Loss**: the model's own token CE on the answer. It reaches the LM LoRA
  weights directly; nothing reads frozen projector features.
* **The v1 classification head** (`FactHead` on pooled projected features)
  is NOT the B2 baseline. Under setting A nothing upstream of it is trainable,
  so `MultitaskTrainer` refuses that setting; the head remains a trainable
  auxiliary objective under settings B/C (mechanism ablation) or a diagnostic
  probe (`models.probing`).

## 5. B7 — fact QA only

The same class-balanced QA sample as B2 (`per_report × n_studies` instances,
same cap and seed) without the report instances, so B7 and B2 see the same
fact supervision. B7 is not expected to write good reports.

## 6. B4 — generative verification

`data.verification` builds instances only where the label sources justify a
target:

| reference label | statement asserting presence | statement asserting absence | statement about change |
|---|---|---|---|
| positive | SUPPORTED | CONTRADICTED | INSUFFICIENT (prior image not in input) |
| explicit negative | CONTRADICTED | SUPPORTED | INSUFFICIENT |
| uncertain (hedged) | INSUFFICIENT | INSUFFICIENT | — |
| unknown / unmentioned | no instance | no instance | no instance |

A finding absent from the reference is never "contradicted". A statement about
change needs a prior image the input never holds: it is INSUFFICIENT, not
false. No laterality or severity claims are generated (no source decides
them). The sampler balances the (statement type, verdict) strata, so the claim
text alone does not reveal the verdict; `text_shortcut_audit` reports the
residual ceiling and travels with every B4 number.

## 7. B3 — shared-backbone alignment

* **Text side**: a fixed vocabulary of 42 canonical statements
  ("Findings: <finding> is present / absent / uncertain.",
  `data.alignment.VOCAB`) encoded by the SAME language model without any image.
* **Image side**: the image-only prompt (no question, no fact): mean-pooled
  last hidden state over the image tokens. Nothing of a gold answer enters it.
* **Loss** (`losses.info_nce_loss`, rectangular): for a group of studies the
  statement truth comes from the label sources — TRUE statements are positives,
  FALSE statements (definite label of the other polarity) are negatives,
  UNKNOWN ones (uncertain / unlabelled) are forbidden and never negatives.
  A definite positive therefore supplies negatives even on IU X-ray; only a
  split with no definite label at all blocks B3.
* **Item = a group of studies** (`align.group_size`, default 4): in-batch
  negatives need several images while mixed-stream training uses batch size 1.
* Both sides go through `MedGemmaBackbone.pooled_embeddings` with the graph
  kept, so the loss reaches the LM LoRA weights.
* No external text encoder was introduced. If the isolated real-model check
  (below) shows no gradient on the LoRA weights, B3 is BLOCKED — that check
  is still NOT_RUN.

## 8. B5 — fixed-weight multitask

`streams:` composes report + fact QA + verify + align into one training list;
per-stream weights are fixed in the config (`weights:`), there is no adaptive
weighting and no routing. Streams mix through gradient accumulation, never
inside one forward (`per_device_batch_size = 1`). The spec asks to combine
objectives only after each passed its checks: fact QA and verification are
token-CE streams (checked); the alignment stream's real-model check is pending,
so a B5 run is not authorised before it.

## 9. B6 — text-only control

Instances carry no image (`image_paths = []`), the instruction states that no
image is provided and names no finding; the collated batch has no
`pixel_values`. Text-only generation was broken before this task (the
processor received an empty image list and raised) and is fixed
(`generate_report`, covered by the GPU test).

## 10. Losses, normalisation, masks

| stream | loss | mask | denominator | empty batch |
|---|---|---|---|---|
| report / QA / verify / text | token CE (`report_loss`, `fact_qa_loss`) | prefix-verified assistant span | mean over supervised tokens, then mean over the accumulation window (each instance weighs equally) | `fact_qa_loss` → (0.0, 0) |
| evidence-weighted report (M2 arm E) | `weighted_report_loss` | per-token weights located by re-tokenising the target | Σ w_t | raises when every weight is 0 |
| rank_cf | hinge on log p(YES) − log p(NO) | explicit positives / negatives only | pairs in the batch | (0.0, 0) |
| align | InfoNCE | truth-aware positive / forbidden masks | rows with a positive | 0 with `effective_negative_count = 0` |

Every loss is finite with eligible supervision (tested), and a batch without
eligible labels produces no instance rather than an error.

## 11. Gradient-flow verification

`scripts/check_objectives.py -c <config> [--steps N]` runs each objective of a
config ALONE through forward + backward on the real 4B model and records the
loss, its finiteness, the gradient norm per module group, the trainable tensors
with a non-zero gradient by LoRA side, and whether any frozen parameter
received a gradient. `lora_A` is expected to carry none before the first
optimizer step (LoRA's B is initialised to 0); `lora_B` must carry one.

Executed 2026-12-01 (16 train studies, batch 1, one optimizer step, LoRA
setting A, 238 LM LoRA tensors), artifact
`<outputs_root>/metrics/objective_checks_20261201-142520.json`:

| objective | loss | lora_B with grad | lora_A with grad after one step | frozen tensors with grad |
|---|---|---|---|---|
| b1:report_sft | 2.79325 | 238/238 | 238/238 | 0 |
| b2:fact_qa | 0.18023 | 238/238 | 238/238 | 0 |
| b2:report | 2.36137 | 238/238 | 238/238 | 0 |
| b6:text_only | 2.18168 | 238/238 | 238/238 | 0 |
| b7:fact_prediction | 0.00174 | 238/238 | 238/238 | 0 |
| cf_matched_rank / cf_shuffle_control : rank_cf | 2.375 | 238/238 | — (no step) | 0 |
| cf_random_rank : rank_cf | 0.500 | 238/238 | — (no step) | 0 |

A third run (64 train studies, backward only, idle card 2, 76 s;
`objective_checks_20261201-152926.json`) covered the remaining streams, and a
fourth (`objective_checks_20261201-154113.json`, 39 s) the B4 task list itself
(`verification` loss 5.214, 238/238, 0 frozen):
b3 `align` loss 1.398 at a 21,954 MB peak; b5 `align` 1.010 at 21,944 MB;
b5 `verification` 5.482; every one with lora_B 238/238 and 0 frozen tensors
with a gradient. The alignment group of 4 studies runs close to the 24 GB
limit (42 statement forwards and 4 image forwards keep their graph); a smaller
`group_size` is the first thing to try if a run runs out of memory.

The ranking rows come from a second run (64 train studies, backward only,
peak 17.9 GB; `objective_checks_20261201-152549.json`). That check failed
twice for real reasons that were fixed: pairs could join two studies of one
patient (now excluded), and the frozen vision tower kept activations for an
unreachable backward under gradient checkpointing and exhausted a 24 GB card
with the rows of a pair (setting A now runs the vision tower and projector
under `no_grad`; one row per forward). Two further defects were caught by
the real-model checks and fixed: the alignment forward mixed CPU and CUDA
masks (stand-in tests cannot see device placement), and the question-token
span was counted from tokenised pieces instead of being located in the real
token ids (off by one with the real tokenizer).

Unit tests (CPU stand-ins, `tests/test_fact_qa_training.py`,
`tests/test_counterfactual_ranking.py`, `tests/test_verify_align_streams.py`,
`tests/test_evidence_filter.py`): each objective alone reaches the LoRA
tensors and no frozen parameter; the loss is finite; a batch without eligible
labels is handled.

## 12. Checkpoints and resume

Unchanged contract (`training/checkpoint.py`): adapter + optimizer + scheduler
+ RNG + data position; a resumed run is bit-identical on CPU stand-ins.
Training-dynamics snapshots (`snapshot_every_steps`) are adapter-only and not
resumable. Mixed streams keep the same contract because the training list is
fixed for the run.

## 13. What is not done

* No full training run of any baseline (Phase 3, approval required); the
  bounded trainings are in `docs/phase2_smoke_test_report.md` §5.
* B6 is a control: its report quality is not an upper bound on anything.
