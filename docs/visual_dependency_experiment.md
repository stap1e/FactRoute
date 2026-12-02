# M0 — visual dependency experiment (task B, H0)

Status: IMPLEMENTED and unit-tested (`tests/test_visual_dependency.py`,
12 tests). Real model: scoring-only smoke on 1 study and the full smoke (4
studies, two checkpoints, report generation, reference loss) both passed on
2026-12-01 (§6). No number here supports or refutes H0.

## 1. Question

Does the model's answer to a medical fact question — and its report — depend
on the image, or mostly on language priors? M0 is the instrument; H0
(text-dominated shortcut learning) predicts that report agreement can improve
while visual sensitivity does not.

## 2. Conditions (same study, checkpoint, question, candidate set, decoding)

| condition | input | limitation (reported with every number) |
|---|---|---|
| `correct_image` | the study's own image(s) | — |
| `no_image` | the question without any image | out-of-distribution: the prompt has no image block at all; a change conflates missing visual evidence with a format shift |
| `neutral_image` | a fixed black frame | out-of-distribution: not a radiograph; separates "image present but uninformative" from "image absent" |
| `random_image` | another patient of the same split | in-distribution but unmatched (view, patient, co-occurring findings differ) |
| `similar_image` | another patient's image with the closest report-label profile | matched on labels only; visually dissimilar images can share a profile |
| `matched_opposite_image` | the study's matched pair partner for one target observation (`data.matched_pairs`: explicit positive vs explicit negative, same view, closest non-target profile) | observational match, not a causal counterfactual |
| `correct_image_neutral_context` | own image + a context line without finding information | — |
| `correct_image_misleading_context` | own image + a context asserting the OPPOSITE of the target's reference polarity | robustness intervention, not a clinically valid input |

No-image and neutral-image controls are never interchangeable. Every
condition records what it used (`image_study_id`, `image_patient_id`, pixel
fingerprints of the study's images and of the images actually scored), so a
consumer can verify that `correct_image` holds the study's own pixels and that
swaps never come from the same patient or another split (the pool is refused
if it holds another split).

## 3. Fact scoring

Candidates are scored by the conditional **sequence** log-likelihood of the
whole answer in the assistant turn (`MedGemmaBackbone.score_questions`):

    score(c) = Σ_t log p(c_t | prompt, image, context, c_<t),  c ∈ {YES, NO, UNCERTAIN}

* the candidate tokens are taken from the tokenisation of prompt + candidate
  and must extend the prompt's tokens exactly (the label-mask discipline), so
  a boundary merge can never shift the scored span;
* candidates are the exact answer strings; no casing or whitespace variants
  are mixed within one comparison;
* length handling: the primary score is the total log-likelihood; the
  per-token mean is reported alongside as a sensitivity variant and never
  mixed into a comparison ("UNCERTAIN" is more than one token);
* probabilities = softmax of the totals over the candidate set;
* each question is scored in its own forward: bf16 forwards are not
  batch-invariant (about 0.12 nats were measured between batch compositions),
  and a question must sit in the same batch under every condition.

The v1 first-token readout (`predict_fact`) is kept only for that legacy
comparison; B7 evaluation uses the sequence scores.

## 4. Metrics (`evaluation.visual_dependency`)

| quantity | definition |
|---|---|
| fact accuracy | argmax answer equals the reference label, over eligible cells; with the majority-class rate |
| visual contribution G | log p(y_k \| correct) − log p(y_k \| condition) for the reference answer y_k, eligible cells only, overall and by reference polarity |
| target sensitivity S | mean over matched pairs of p(YES \| positive image) − p(YES \| negative image) |
| non-target disturbance D | mean \|p(YES \| correct) − p(YES \| condition)\| over observations whose polarity is KNOWN and equal under both images; two unknown labels never count as "unchanged" |
| context effect | answer change between the neutral and the misleading context; "follows context" = was correct under the neutral context and now asserts the context's claim |
| report level | NLG metrics, abstention rate (fewer than 5 words or no stated finding), report length, positive omission / unsupported positive rates via the rule parser (unaudited instrument), uncertainty answering |
| reference report loss | teacher-forced loss of the reference findings under each image condition |

Target-specific conditions also ask the non-target questions (for D); their
accuracy and G use the target only.

## 5. Training dynamics

`run_motivation.py m0 --adapter label=path` (repeatable) evaluates the same
studies under several checkpoints and stores per-checkpoint summaries; a
training run can write adapter-only snapshots (`snapshot_every_steps`) for
this purpose. Recorded per checkpoint: step, fact accuracy, visual
contribution, target sensitivity, non-target disturbance, context effect,
report metrics and reference loss. Unsupported statement and omission rates
come from the rule parser and carry its caveat.

A **trained text-only baseline** (B6) is a different object from removing the
image at inference time: pass `--text-only-adapter <B6 adapter>` and it is
evaluated separately as a language-prior control, never as an upper bound.

## 6. What ran (2026-12-01, idle cards)

Full smoke — `run_motivation.py m0 --dataset mimic_cxr --split val --limit 4
--adapter base --adapter step48=<the 2026-11-25 16-study overfit adapter>
--max-new-tokens 96`, card 7, exit 0, artifact
`<outputs_root>/m0/mimic_cxr/val/20261201-152440/` (8 conditions, 195 records
per checkpoint, 5 matched pairs, all same view). The second checkpoint is an
adapter overfit on 16 studies; it stands for "a checkpoint along training",
not for B1.

| condition | base: fact acc. (n = 16) | base: G | base: D | step48: fact acc. | step48: G |
|---|---|---|---|---|---|
| correct_image | 0.688 | — | — | 0.688 | — |
| no_image | 0.250 | 0.946 | 0.533 | 0.313 | 0.075 |
| neutral_image | 0.313 | 1.066 | 0.468 | 0.313 | 0.374 |
| random_image | 0.688 | 0.514 | 0.000 (n = 1) | 0.688 | 0.149 |
| similar_image | 0.750 | 0.513 | 0.017 | 0.750 | 0.302 |
| matched_opposite_image (targets) | 0.200 (n = 5) | 4.853 | 0.002 | 0.400 | 1.931 |
| correct_image_neutral_context | 0.688 | 0.029 | 0.023 | 0.688 | −0.139 |
| correct_image_misleading_context (targets) | 0.308 (n = 13) | 3.213 | 0.112 | 0.462 | 1.102 |

Majority-class rate 0.5625 on these cells. Base: the misleading context is
followed in 7 of 13 targets; target sensitivity 0.62 over 5 pairs (0.99
consolidation, 1.00 edema, 0.06 pneumonia). step48: followed in 5 of 13,
sensitivity 0.49. Reports: base correct image 46.8 words, positive omission
0.40, unsupported positive 0.73 (rule parser); neutral image 29.0 words with
omission 1.00 — an emptier report with fewer unsupported statements, which is
exactly why length and recall travel with every factuality number. Reference
report loss (base): correct 2.524, no image 2.599, neutral 2.631, random image
2.799.

What this does and does not show: every path produces finite, structured
output under all conditions, on two checkpoints. With a random other patient's
image the base model's fact accuracy equals its accuracy with the correct
image on these 16 cells, while the reference loss is 0.28 higher — a smoke
observation on 4 studies (possibly images seen in pre-training) that M0 at
scale is designed to measure properly. A scoring-only run on 1 study
(`20261201-140311`, old question wording) passed earlier the same day. A
previous attempt was stopped after it had revealed two defects (fixed): the
target-specific conditions inflated their accuracy with non-target records,
and the report-loss increase had its sign reversed.

## 7. Interpretation limits

* reference labels are report-derived weak supervision, not image truth;
* a matched pair is an observational match;
* correct fact prediction does not demonstrate visual grounding;
* a linear probe is a measurement instrument, not an oracle;
* smoke-scale numbers (1–8 studies) are not evidence for or against H0.

## 8. Reproduce

```bash
python scripts/run_motivation.py m0 --dataset mimic_cxr --split val --limit 4 \
    --adapter base --adapter step48=<ckpt_dir>            # all conditions, generation on
python scripts/run_motivation.py m0 --dataset mimic_cxr --split val --limit 4 --no-generate
```

Outputs: `<outputs_root>/m0/<dataset>/<split>/<run_id>/` — `records_<ckpt>.jsonl`
(one row per study × condition × observation), `pairs_<ckpt>.jsonl`,
`predictions_<ckpt>.jsonl` (schema-checked), `summary.json`, `summary.md`,
`run_meta.json`.
