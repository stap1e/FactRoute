# Counterfactual-style visual supervision protocol (task F, H5)

Status: pair construction, ranking loss, control arms and the stream trainer
are IMPLEMENTED and unit-tested; the real-model isolated gradient check of the
ranking objective PASSED on 2026-12-01 (§6; after the failures it exposed were
fixed); no training run of any arm. No result below supports or refutes H5.

## 1. Hypothesis and falsification

H5: matched positive–negative image pairs may encourage the model to respond to
visual semantic differences rather than to disease co-occurrence or linguistic
priors. Prediction: matched-pair supervision improves target-specific visual
sensitivity and performance on uncommon disease combinations relative to
ordinary fact supervision and to random-pair controls. Falsified if the
improvement disappears after controlling for labels, sample exposure, training
budget and matching quality.

## 2. Pair construction (`data.matched_pairs.build_pairs`)

A pair (a, b) for observation k requires:

* a supervision-eligible **positive** label for k in a and an **explicit
  negative** in b (`data.label_semantics`); a stored `0.0` alone is never a
  negative, so IU X-ray (no explicit-negative source) yields no pairs;
* different patients (a real-data check caught the missing exclusion; fixed
  and unit-tested);
* one split — train, val or test are never mixed (enforced);
* the same view signature when `require_view` (MIMIC: PA / AP); studies
  without view metadata pair only with each other;
* never a near-duplicate image: with 8×8 gray thumbnails (`signatures`) a
  negative whose mean gray-level difference to the positive is below 4 is
  excluded (a cheap detector; "where detection is feasible");
* the closest non-target label profile among the unused candidates
  (`match = profile`): Hamming distance over the other 13 resolved polarities
  where "unknown" is a state of its own and is never read as "absent".

One negative per positive; positives in a seeded order over a sorted list, so
the result is a pure function of (entries, seed, match). Acquisition
conditions beyond the view (image size, study date) are on the host
(`mimic-cxr-2.0.0-metadata.csv`, loader in `data.label_sources`) but not yet
used for matching — recorded as missing metadata handling.

Observationally matched studies are NOT single-variable causal
counterfactuals: the match is on report-derived labels, not on pixels.

Three pairings:

| `match` | meaning | arm |
|---|---|---|
| `profile` | closest non-target profile | matched-pair ranking |
| `random` | uniformly random unused negative | random-pair ranking control |
| `shuffled` | the profile-matched pairs with their negatives re-assigned (label-preserving; a re-assignment that would pair one patient with itself or break the view constraint keeps its original partner) | pair-shuffling control |

No arm trains on deliberately false labels.

Matching-quality diagnostics (`pair_quality`): number of pairs, same-view
fraction, non-target distance (mean / median / min / max), known-unchanged
non-target count. Measured on 400 MIMIC train studies, all observations,
seed 1: 97 pairs per pairing, 0 same-patient or cross-split; pneumonia:
matched non-target distance mean 3.04, random 3.70, shuffled 3.04; same-view
fraction 1.0. Plumbing numbers, not results.

## 3. Ranking objective

    s_k(I) = log p(YES | I, q_k) − log p(NO | I, q_k)        whole-answer sequence scores
    L_CF    = max(0, margin − s_k(I_positive) + s_k(I_negative)),  averaged over pairs

The same question, prompt template and candidate scoring serve both images.
Scores keep their graph (`MedGemmaBackbone.answer_scores(grad=True)`); nothing
is detached; the forward runs in eval mode so both images of a pair are scored
under identical weights without dropout noise. Uncertain and unknown cells
never enter (pairs are built from explicit labels only). `margin` is a
config value; no test split is used to choose weights or margins.

Combined objective (config): `L_total = L_report + λ_fact · L_fact + λ_cf · L_CF`
with fixed weights `1.0` in the shipped configs.

## 4. Arms and controls

| arm | config | streams |
|---|---|---|
| standard report SFT | `b1_report_sft.yaml` | report |
| report + fact QA | `b2_report_fact.yaml` | report + fact_qa |
| + random-pair ranking | `cf_random_rank.yaml` | + rank_cf (random) |
| + matched-pair ranking | `cf_matched_rank.yaml` | + rank_cf (profile) |
| label-preserving pair shuffling | `cf_shuffle_control.yaml` | + rank_cf (shuffled) |
| evidence filtering only | `motivations/m2_b_evidence_removal.yaml` | report, M2 arm B |
| evidence filtering + fact QA | `efb_fact_qa.yaml` | report (B) + fact_qa |
| evidence filtering + fact QA + matched ranking | `efb_fact_qa_matched_rank.yaml` | report (B) + fact_qa + rank_cf |

Budget accounting: `run_meta.json` records instances and **image units** per
stream (a rank item shows both sides of its pair) and the optimizer-step count.
On the first 96 train studies the three ranking arms each expose 96 report +
90 QA + 19 rank items. Arms without a rank stream show fewer image units at
the same number of instances; a matched-pair effect explained by that extra
image exposure must not be claimed. Remaining mismatches are to be reported
per comparison, not averaged away.

Exposure of the rank stream: `rank_cf.per_report × n_studies` items drawn
uniformly over the observations that have pairs. Observations with enough
explicit negatives must be chosen from TRAIN counts
(`docs/fact_label_semantics_audit.md` §5: pleural_other 55, lung_lesion 484,
atelectasis 493 explicit negatives in train), never from outcomes.

## 5. Training infrastructure

* `data.streams.compose_streams` builds the training list of an arm and its
  exposure summary (pure function of entries, spec, seed).
* `StreamDataset` / `StreamCollator` serve token streams and the ranking
  stream; a batch holds ONE stream kind, streams mix through gradient
  accumulation (`per_device_batch_size = 1`).
* `Trainer(stream_objectives=..., stream_weights=...)`: batches with a `kind`
  go through their own objective; per-stream losses are logged at every step
  (`loss_by_stream`).
* Optional non-target consistency objective: NOT implemented, disabled by
  default as the task document requires; it must not be combined with the
  ranking experiment before the ranking mechanism is evaluated alone.

## 6. What failed and was fixed

* pairs could join two studies of one patient (caught by the validator on
  real data; exclusion added, regression test);
* the pair record stored a search placeholder instead of the true non-target
  distance for random pairs (fixed);
* pair construction depended on the input order (sorted first);
* the ranking forward with the graph kept exhausted a 24 GB card: under
  gradient checkpointing the frozen SigLIP kept activations for a backward
  that cannot reach it. In setting A the vision tower and projector now run
  under `no_grad` and each row has its own forward.

## 6.1 Real-model isolated check (executed 2026-12-01)

`scripts/check_objectives.py -c cf_matched_rank -c cf_random_rank -c
cf_shuffle_control --limit 64 --batch 1 --steps 0`, LoRA setting A, idle card
2, 72 s; artifact
`<outputs_root>/metrics/objective_checks_20261201-152549.json`:

| arm : stream | loss | peak GPU | lora_B with grad | lora_A with grad | frozen with grad |
|---|---|---|---|---|---|
| cf_matched_rank : rank_cf | 2.375 | 17,913 MB | 238/238 | 0/238 (expected before the first step) | 0 |
| cf_random_rank : rank_cf | 0.500 | 17,942 MB | 238/238 | 0/238 | 0 |
| cf_shuffle_control : rank_cf | 2.375 | 17,943 MB | 238/238 | 0/238 | 0 |

The 64 studies yield 6 rank items (consolidation 1, edema 1, pneumonia 2,
pneumothorax 1, support devices 1); all 6 pairs same view; non-target distance
mean 2.5 (min 1, max 4); known-unchanged non-targets mean 0.33. One random
pair already satisfies the margin (its hinge is 0.5 = margin − gap). These
numbers show that the
objective runs and reaches the LoRA weights; they are not evidence about H5.

## 6.2 Bounded training of the matched arm (executed)

`train.py -c configs/baselines/cf_matched_rank.yaml --limit 64`, card 2: 134
instances (64 report + 64 fact QA with YES 35 / NO 16 / UNCERTAIN 13 + 6 rank
items; image units 64 / 64 / 12), 25 optimizer steps over 402 micro-batches,
3 epochs, loss 1.749 → 0.437, peak 18,431 MB, 0 truncated. The rank hinge was
2.375 at its first step (the isolated check's value for the same pair) and
reached 0 within the run; the per-stream losses are logged at every step.
Plumbing evidence only.

## 7. Not done

* Any full training run of the arms; the random-pair and pair-shuffling arms
  were not trained even in a smoke.
* Use of acquisition metadata beyond the view for matching.
* Near-duplicate exclusion on real data (implemented; the signatures are not
  yet computed by the stream builder).
