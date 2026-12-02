# Phase 3B — proposed fair Stage-B comparisons (PLAN, nothing trained)

Status: PLAN. No Stage-B model was trained, no auxiliary supervision was run,
and no candidate method is declared successful. The only trained model of
Phase 3A is the single-seed B1 pilot. Numbers below marked "measured" come
from the pilot's training log and from dry compositions of the training
streams on the frozen 20,000-study manifest (no model involved).

## 1. What has to be held equal, and why

B1 is report SFT on one image per study. Every auxiliary-supervision arm adds
instances to the same report stream, so it automatically gets **more optimizer
updates, more image forwards, more supervised tokens and more GPU-hours** than
B1. A gain of such an arm over B1 therefore has at least three candidate
explanations — the auxiliary objective, the extra compute / extra training,
and the extra image exposure — and a comparison is only informative if it
separates them. Two complementary protocols do that; both are needed.

## 2. Measured stream composition (pilot manifest, 20,000 studies, seed 2026)

| arm | stream | instances | optimizer steps (accum. 16) | × B1 steps | extra vs B1 |
|---|---|---|---|---|---|
| B1 | report | 20,000 | 1,250 | 1.00 | — |
| B2 | report + fact QA (1 per report, cap 2 / study) | 38,642 | 2,416 | 1.93 | 18,642 QA (YES 7,166 / NO 6,701 / UNCERTAIN 4,775) |
| CF-Random | report + QA + rank 0.25 (`match: random`) | 43,642 | 2,728 | 2.18 | + 5,000 rank items, each 2 images |
| CF-Matched | report + QA + rank 0.25 (`match: profile`) | 43,642 | 2,728 | 2.18 | + 5,000 rank items (matched pairs) |
| CF-Shuffle | report + QA + rank 0.25 (`match: shuffled`, label-preserving control) | 43,642 | 2,728 | 2.18 | + 5,000 rank items (same negatives, re-assigned) |
| B5 (definition preserved) | report + QA + verification 0.5 + alignment 0.25 | 49,892 | 3,119 | 2.49 | + 10,000 verification, 1,250 align groups |

B5 is **report, fact, alignment and verification supervision at fixed
weights** — the counterfactual ranking objective is not part of B5 and must
not be added to it silently.

Measured unit costs (one RTX 4090, bf16, gradient checkpointing, LoRA
setting A, batch 1): report instance **0.569 s** (completed B1 pilot:
9.10 s/step, 75.35 supervised tokens/report = 1,507,015 tokens, 3.24 GPU-h
for 20,000 single-image studies, peak 10,716 MiB);
two-image rank item and four-image align group only roughly known from the
Phase-2 smokes (0.6–1.2 s and ≈ 3.5 s, peaks 18.4 GB and 22.3 GB).

## 3. Protocol 1 — equal report exposure

**Question answered:** *what does adding the stream do to a model that saw
exactly the same reports?*

* Every arm consumes the identical report stream (the frozen 20,000-study
  manifest in the same seeded order; later the full training manifest), the
  same number of epochs, the same optimizer, schedule shape and seed.
* Extra streams are additive; their exposure is recorded per arm: fact-QA
  instances by answer class, rank items by pairing (and the pair ids),
  verification instances by stratum, align groups.
* Primary reference: B1 at the same epoch count.
* Secondary reference (controls the extra updates): the B1-Extended snapshot
  at the arm's own optimizer-step count (§5).
* Statistics: paired patient-clustered differences on the fixed validation
  sheet; Holm across the arms of the family; seeds 2026 / 1024 / 3407.

**Confound left open by Protocol 1 alone:** extra compute and extra image
exposure. It is removed by Protocol 2 and by the arm triangle of §4.

## 4. The controls that separate sampling from the ranking objective

| contrast | holds equal | isolates |
|---|---|---|
| CF-Matched vs CF-Random | instances, steps, images per item, hinge | value of a *profile-matched* negative image |
| CF-Matched vs CF-Shuffle | same negatives, same number of items | value of the *pairing* (labels re-assigned) |
| CF-Matched vs **CF-Matched-QA** (new control) | same pairs, same two images per item, same number of steps | the **ranking loss** itself |

**CF-Matched-QA** = report + fact QA + a pair stream without ranking: for
every matched pair of CF-Matched, two fact-QA instances (the target question
on the positive image with target YES, on the negative image with target NO)
replace the rank item. It has the same image forwards and optimizer updates
as CF-Matched; it adds about 2 × 2 supervised answer tokens per item instead
of a hinge on candidate log-likelihoods — the difference is recorded. Without
this arm an effect of CF-Matched could be "the model simply saw the matched
images and their labels more often". The arm needs a small stream
implementation (`pair_qa`) and its own isolated objective check before any
run; it is Phase 3B tooling, not part of Phase 3A.

## 5. Protocol 2 — equal computational budget

**Question answered:** *at the same cost, is the auxiliary arm still better
than plain SFT — and better than plain SFT given the same extra compute?*

* **Budget unit:** GPU-hours of training on one card, reported together with
  optimizer updates, image forwards, supervised tokens and processed tokens
  (prompt + image tokens + target). FLOPs are estimated per instance as
  `f(T) = 6 · N_LM · T_LM + 2 · N_vision · P` (forward + backward through the
  frozen base for the LoRA path; `N_LM` = language-model parameters the
  activations pass, `T_LM` = text + image tokens, `P` = vision patches) and
  reported as a range with the formula stated.
* **Truncated arms:** each auxiliary arm is scheduled to the B1 budget
  (same optimizer steps and, as closely as practical, the same image
  forwards): e.g. B2 at B1's 1,250 steps sees ≈ 10,355 reports + ≈ 9,645 QA
  instances — the same compute, less report exposure. The truncation rule
  (interleave then cut at step N; which QA instances survive by class) is
  fixed before the run and recorded.
* **Compute-matched extended-SFT control (B1-Extended):** plain report SFT
  with the compute of the longest arm (≈ 2.18 × B1 steps for the CF arms,
  2.49 × for B5). Primary form: **more data, same single pass** — a
  patient-disjoint superset of the pilot manifest drawn from the training
  complement with the same seeded whole-patient rule (≈ 43,642 studies for
  the CF arms), with adapter snapshots at 1,250 / 2,416 / 2,728 / 3,119 steps
  so that one trajectory yields the compute-matched reference for every arm.
  Secondary form (optional): two passes over the 20,000 studies — a different
  object (repeat exposure), reported separately, never pooled.
* Comparisons: arm(truncated) vs B1 (same compute); arm(full) vs
  B1-Extended@(arm's steps) (same compute, same updates).
* Every arm's measured GPU-seconds, steps, image forwards, supervised tokens
  and processed tokens are tabulated next to its result; an arm whose cost
  deviates from its reference by more than 5 % is flagged.

## 6. Priority order and scale

1. **B1, B1-Extended, B2, CF-Random, CF-Matched, CF-Shuffle** (+ the
   CF-Matched-QA control as soon as its stream exists).
2. **B5 is deferred** until the simpler controls have been evaluated; its
   definition stays report + fact + alignment + verification.
3. B3 / B4 standalone, the `efb_*` combinations, M2 arms and fact-conditioned
   generation stay outside the first comparison.

Scale: run the first controlled comparison on the **frozen 20,000-study
manifest** (≈ 6.6 GPU-h for B2, ≈ 7–9 GPU-h per CF arm, ≈ 7.4 GPU-h for
B1-Extended; ≈ 40 GPU-h of training plus ≈ 2 GPU-h of evaluation per arm),
then repeat the surviving contrasts on the full training manifest only with a
new authorisation. Multi-seed (3 seeds) only for arms that enter a
confirmatory claim.

## 7. Tooling needed before Phase 3B (not built in Phase 3A)

* trainer: per-step processed-token count (prompt + image + target) in the
  logs, for the budget table; a truncation-at-step option for Protocol 2;
* data: `pair_qa` stream (CF-Matched-QA) + its objective check;
* data: the B1-Extended superset manifest (patient-disjoint from the pilot's
  complement);
* evaluation: the Phase-3A sheet and cache are reused unchanged (same facts,
  same controls), so every arm is comparable to the pilot checkpoints.

## 8. Discipline

* No candidate method is declared successful before an independent
  confirmatory evaluation (≥ 3 seeds, pre-registered contrasts, test split
  scored once per approved arm).
* Test split untouched throughout Phase 3B pilots.
* Arms are never compared across different training populations; the pilot
  manifest is the common reference population.
## 9. Phase 3A calibration update and gating for Stage B

Incorporated after completion of the single-seed B1 pilot (`docs/phase3a_final_decision.md`):

* **Measured baseline budget**: B1 1-epoch pilot on the frozen 20,000-study
  manifest consumed **3.24 GPU-h** (1,250 steps, 20,000 images, 1,507,015
  supervised tokens, 0.569 s/instance). At this measured rate, Protocol-1
  single-seed projections on the same manifest are ≈ 6.2 GPU-h for B2 (2,416
  steps), ≈ 7.0–9.0 GPU-h per CF arm (2,728 steps), and ≈ 7.1 GPU-h for
  B1-Extended at 2,728 steps (≈ 43,642 studies).
* **Primary visual endpoints updated by Phase 3A**: because B1 softens answer
  probabilities (mean confidence 0.976 → 0.769), log-probability `V_t` and
  `D_t` conflate visual selectivity with calibration shift. Stage B primary
  visual endpoints should therefore lead with **accuracy-based image
  advantage** (correct image minus no-image / constant / random controls),
  **direct Fact QA accuracy** (overall + explicit-negative stratum), and
  **matched-pair pairwise discrimination accuracy** alongside **non-target
  disturbance**, keeping `V_t` and `D_t` as secondary likelihood diagnostics.
* **Prerequisites before launching Stage B auxiliary arms**:
  1. Replicate B1 across at least two additional seeds (e.g., 1024, 3407;
     ≈ 3.3 GPU-h each) on the same 20,000-study manifest to measure seed
     variance.
  2. Diagnose B1's two observed generation failure modes on the cached
     outputs (CPU-only): AP-only header-only termination (8.5 % of full val,
     96/605 AP vs 0/526 PA) and stock-text concentration (36.3 % of full val
     in top-3 strings).
  3. Authorise evaluation-only independent image truth (VinDr-CXR PA test
     set, `docs/phase3a_independent_visual_evaluation_plan.md`) so visual
     claims are not restricted to report-derived CheXpert labels.
  4. Apply the H3 feasibility fallback (`docs/phase3a_statistical_feasibility.md`
     §8): evaluate **overall** supervision effects (B1 / B1-Extended / B2 /
     CF-Random / CF-Matched / CF-Shuffle) without making a selective-repair
     (M4) or adaptive-routing claim until an adequately powered mechanism
     cohort exists. B5 remains deferred and preserves its original definition
     (Report + Fact + Alignment + Verification — no counterfactual ranking).
