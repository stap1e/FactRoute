# Phase 3 experiment plan — strictly staged (requires user approval before anything runs)

Status: DRAFT FOR APPROVAL. **Nothing in this plan has been executed.** Phase
0–2 authorised only infrastructure, unit tests and bounded smoke tests. Every
run below is a formal experiment and needs the user's explicit approval, stage
by stage. One run = one card; the host shares its 8 × 24 GB cards with other
projects. `experiments/RESULTS.md` stays empty until Level-3 rows exist.

Status vocabulary: SMOKE-VALIDATED (Level 1 passed in Phase 2) / READY
(infrastructure and isolated checks passed) / BLOCKED (stated blocker) /
PENDING_APPROVAL.

## 0. Three evidence levels — never mixed

| level | what it is | sample | what its numbers may be used for | status |
|---|---|---|---|---|
| **L1 Engineering smoke validation** | tiny samples on the real 4B model; proves a pipeline runs end to end | ≤ 64 studies | nothing scientific. No number from it is quoted as a result | **DONE in Phase 2 for every component below** (`docs/phase2_smoke_test_report.md`, `docs/layerwise_probe_40study_smoke_results.md`). Not repeated |
| **L2 Baseline calibration pilot** | B0 instrument pass + ONE B1 training run | 20,000 train studies; val split only | throughput, VRAM, loss trajectory, the epoch-budget decision, instrument variance and the INPUTS of the power analysis | PENDING_APPROVAL (§2) |
| **L3 Confirmatory scientific experiment** | pre-registered arms, full budget, ≥ 3 seeds, test split scored once per approved arm | full splits | hypothesis rows in `experiments/RESULTS.md` | PENDING_APPROVAL, stage by stage (§3, §4) |

A Level-2 number never becomes a Level-3 row by being re-measured on the same
adapter: the pilot adapter is a calibration object and is discarded.

## 1. Stage order and gates

```
E0 parser audit (human, no GPU) ──────────────┐ (needed only by the deferred parser-dependent items)
                                              │
STAGE A  reference points + instruments       │
  A1 B0 zero-shot  →  P0–P3 PILOT (L2)  →  GATE A
  A2 B1 full · A3 B6 full · A4 M0 · A5 M3     │
                                              ▼
STAGE B  supervision arms (L3)               GATE B
  B-a B2 fact QA · B-b random-pair · B-c matched-pair (+ shuffle control) · B-d B5
                                              ▼
STAGE C  M4 repair matrix → formal H3 gate   GATE C
  router (Phase 4) ONLY if the gate passes
```

No stage starts before the previous gate is passed **and** the user approves
it in writing. The pilot uses the val split only. The test split is not
touched before Gate A; afterwards it is read exactly twice in Stage A — the
one-time scoring of the B0 reference row (A1) and the final probe scoring of
A5 — never for selection.

## 2. Stage A — reference points and instruments (B0, B1, B6; M0; M3)

| id | level | run | data | budget | measures | hypothesis role | status |
|---|---|---|---|---|---|---|---|
| P0 | L2 | B0 zero-shot instrument pass | MIMIC val (1,151) | inference only | V-a … V-d below | base rates before any training | READY, PENDING_APPROVAL |
| P1 | L2 | B1 pilot training | first 20,000 train studies | 1 epoch = 1,250 steps (≈ 4 h) or 3 epochs = 3,750 steps (≈ 11–12 h) — fixed before the run (§2.2) | loss curve, snapshots | calibration object | READY, PENDING_APPROVAL |
| P2 | L2 | validation of P0 / P1 snapshots | MIMIC val only | ≈ 14–15 h per full pass (+ ≈ 4–6 h with V-d) | V-a … V-d | instrument variance | PENDING_APPROVAL |
| P3 | L2 | calibration report + power inputs | — | CPU | R1–R7 (§2.4) | feasibility of Stages B and C | PENDING_APPROVAL |
| A1 | L3 | B0 zero-shot reference | MIMIC val (the P0 pass) + test scored once | ≈ 1–2 h for the test pass | report NLG, CheXbert F1-14, fact metrics, taxonomy, safeguards | reference row | after Gate A |
| A2 | L3 | B1 report SFT, full train | 145,471 studies | E epochs (E fixed at Gate A) | reference row; snapshot trajectory for §3.2 budgets | reference arm | after Gate A |
| A3 | L3 | B6 text-only | as A2 | as A2 | language-prior ceiling | control of A4 (H0) | after Gate A |
| A4 | L3 | M0 visual dependency | a fixed val subset of 200–500 studies (size fixed after P3) | ≈ 3.3–8 h per checkpoint with generation (55–60 s per study measured) | fact accuracy, visual contribution, target sensitivity S_k, disturbance D, context effect | **H0 test** | after A2 |
| A5 | L3 | M3 layer-wise probes | train → val → test features | features ≤ 0.7 s per study without extra instruments, ≈ 5–10 s with all (not reliably measured); probes on CPU | linear decodability per stage × depth, with all controls | **H2 test** | after Gate A |

* A4 falsifies H0 if report agreement improves while target-specific visual
  sensitivity does not, or if sensitivity is already at ceiling in B0.
* A5 falsifies H2 if late-layer probes ≈ the model's direct fact answer ≈
  report-derived statements, once probe capacity, label reliability, imbalance
  and prompt sensitivity are controlled. Labels come from the official
  CheXpert table (positive / explicit negative), not from the rule parser;
  the report-derived control uses the parser and is reported as an unaudited
  instrument until E0.
* A5 sample size rule: per observation at least 100 rows of each class, i.e.
  n_studies ≥ 100 / prevalence of the rarer class. Explicit negatives are the
  scarce class: support_devices 1.05 % of train studies → ≈ 9,500 studies;
  pneumonia 8.3 % → ≈ 1,200 studies.
* What A-level results may claim: contrasts between arms. MIMIC-CXR may be in
  the backbone's pre-training data, and every fact metric is agreement with
  report-derived labels — independent image-level labels are UNAVAILABLE, so
  true image-level hallucination reduction stays unverified.

### 2.1 The 20,000-study pilot — data split

* **Subset**: the first 20,000 MIMIC-CXR `train` studies in manifest order,
  selected by the existing `--limit 20000` (no code change). 8,157 patients,
  2.45 studies/patient (max 49).
* **Patient disjointness**: 0 patients shared with val (448 patients) or test
  (285); the split is the official record split.
* **Label profile of the subset vs. the full train split** (computed read-only
  from the manifest, no model): positive cells 10.9 % vs 11.0 %, explicit
  negatives 2.8 % (7,778) vs 2.9 % (58,925), masked 86.3 % vs 86.1 %; e.g.
  edema 1,894 positive / 1,248 explicit negative, pneumonia 1,307 / 1,599.
  The subset is representative in label prevalence but covers 13.9 % of the
  train patients; a seeded random subset would cover about 15,100 patients but
  needs a study-list option that does not exist (not requested).
* **Fact-QA stream on this subset**: 18,642 QA instances, answers YES 7,166 /
  NO 6,701 / UNCERTAIN 4,775 — explicit negatives are available, unlike in the
  16-study smokes.
* **Evaluation data**: the official MIMIC val split only (1,151 studies, 448
  patients, 2,198 eligible facts: 1,751 positive, 447 explicit negative; 96.1 %
  of studies hold ≥ 1 eligible fact; 4.9 facts/patient on average, max 79).
  The test split (2,210 studies, 5,233 eligible facts) is NOT used.

### 2.2 Training budget of the pilot

| item | value |
|---|---|
| model / adaptation | MedGemma 1.5 4B IT, LoRA setting A (LM only), r 16, α 32, dropout 0.05 — as every baseline config |
| optimisation | lr 1e-4, AdamW, weight decay 0.01, cosine schedule with 5 % linear warmup, max grad norm 1.0, bf16, gradient checkpointing |
| batch | 1 per step × accumulation 16 (effective 16); `sft_max_length` 896 |
| epochs | **1** (base proposal) or **3** — must be fixed in the config BEFORE the run: the cosine schedule is built from the total step count (`training/trainer.py::build_scheduler`), so a finished 1-epoch run cannot be extended to 3 epochs by `--resume` without a learning-rate discontinuity (read from the code; not tested) |
| instances / steps | 20,000 report instances per epoch = **1,250 optimizer steps** per epoch |
| snapshots | adapter-only `ckpt_step<N>` every 250 steps: 5 in the 1-epoch variant, 15 in the 3-epoch variant (its 1-epoch point is step 1,250); resumable `ckpt_latest` every 50 steps |
| seed | 2026 |
| measured cost | 0.62 s per instance (Phase-2 logs) → ≈ 3.4 h per epoch + load / checkpoint overhead ≈ **3.5–4 h per epoch**; peak VRAM ≈ 10 GB (9,962 MB measured) |
| config | to be created on approval: `configs/pilot/b1_pilot20k.yaml` = `b1_report_sft.yaml` + `training: {epochs: 1, snapshot_every_steps: 250}` (the file is NOT in the repository; its resolved values were checked by a dry composition without training) |
| command | `CUDA_VISIBLE_DEVICES=<idle> python scripts/train.py -c configs/pilot/b1_pilot20k.yaml --limit 20000` — NOT_RUN |

### 2.3 Validation protocol (identical for B0 and every snapshot; val only)

Training has no in-loop validation and no early stopping; validation is the
post-hoc scoring of pre-registered snapshots. Nothing is selected on val
except what the protocol names (the probe regularisation C).

| id | what | sample | instruments | cost per checkpoint (estimate) |
|---|---|---|---|---|
| V-a | report generation + clinical labels | all 1,151 val studies | NLG (BLEU, ROUGE-L, METEOR, CIDEr), CheXbert F1-14, report length, fact metrics in the positive and the explicit-negative scope, hallucination taxonomy, safeguards (recall, omission, length, abstention) | ≈ 40 min at batch 4 |
| V-b | fact readout | all 2,198 eligible val facts | sequence-scored YES / NO / UNCERTAIN per fact | ≈ 15 min |
| V-c | M0 visual dependency | first 200 val studies (≈ 380 target facts + the matched pairs among them) | G, S_k, D, context effect; generation only for B0 and the final snapshot | ≈ 3.3 h per checkpoint with generation (55–60 s per study, measured on 4 studies); ≈ 0.6 h without generation (≈ 10 s per study, ESTIMATED from the 0.39 s per scored instance of the B7 smoke — not measured) |
| V-d | layer-wise features (optional) | 500 train studies inside the pilot subset + 500 val studies | all stages and depths, question tokens, direct fact answer, generated reports | ≈ 2–3 h per checkpoint (≤ 0.7 s per study without extra instruments, measured; ≈ 5–10 s with all instruments, NOT reliably measured) |

Snapshots scored with V-a + V-b: B0 and steps 250 / 500 / 750 / 1,000 /
1,250 (≈ 5.5 h; the 3-epoch variant adds 2,500 and 3,750, ≈ 7.5 h). V-c: the
four intermediate snapshots of the first epoch without generation (≈ 2.4 h)
and B0 + the final snapshot with generation (≈ 6.6 h). V-d, if included: B0
and the final snapshot (≈ 4–6 h). Patient-clustered bootstrap intervals are
reported for every metric.

### 2.4 Power-analysis requirements (binding for the approval of Stages B and C)

1. **R1 — fixed before the pilot outcomes are looked at**: the estimands, the
   smallest effect size of interest (SESOI) and the number of confirmatory
   contrasts per stage. Proposed: Stage B primary = paired difference in
   target-specific visual sensitivity (M0) between an arm and its reference on
   the same facts, SESOI 0.05; Stage C primary = net repair
   U = R − η·D per state, SESOI 0.10 in the repair rate; power ≥ 80 %
   (90 % preferred) at two-sided α = 0.05 after Holm correction.
2. **R2 — inputs the pilot must measure on val**: the base wrong rate η of B0
   per observation; the numbers of initially-wrong and initially-right facts;
   the within-patient ICC of the per-fact outcomes; the mean cluster size
   (4.9 facts/patient is known); the pairing correlation ρ between two
   checkpoints' outcomes on a fact; the per-observation counts.
3. **R3 — computation**: `analysis.repair_matrix_analysis.power_paired_cluster`,
   `facts_for_power` and `simulate_power` with the measured inputs → facts,
   patients and seeds required per arm for every planned contrast; the
   simulation must confirm the analytic figure.
4. **R4 — supply check**: the requirement is compared with what val can
   supply. Known today: 2,198 eligible facts / 448 patients. Only
   initially-wrong facts inform the repair cells — with η = 0.3 that is ≈ 660,
   against a planning requirement of 685–1,369 facts per arm for a 0.10 gap
   (`docs/repair_matrix_and_power_analysis.md` §5). **Val alone is probably
   insufficient for the repair cells at the 0.10 SESOI** unless the pairing
   correlation is high; the pilot decides.
5. **R5 — written rule if power is insufficient**, chosen before Stage B:
   (a) fewer arms / contrasts (fewer Holm terms); (b) a larger stated SESOI;
   (c) more seeds (reduces training variance, not fact-sampling variance);
   (d) the single pre-registered scoring of the test split (5,233 eligible
   facts / 285 patients) once per approved arm — the only permitted use of
   test; or (e) declare the contrast unanswerable at this budget.
6. **R6 — instrument variance**: bootstrap intervals of every V-a … V-d metric
   at n = 200 / 500 / 1,151 studies are reported, so that Stage-B effect
   sizes can be read against the noise of the instrument.
7. **R7 — no hypothesis verdict** is drawn from the pilot; the pilot adapter
   is not a result row.

### 2.5 Gate A (entry to the Level-3 arms and to Stage B)

All of: P0–P3 complete and the calibration report reviewed; the power plan of
R3–R5 accepted in writing; the epoch budget E chosen; a GPU allocation named;
the Phase-2 code committed (so that Phase-3 runs record a clean commit instead
of `30a6d1f-dirty`).

## 3. Stage B — supervision arms (L3)

### 3.1 Arms and contrasts

| id | arm | config | stream (per report) | primary contrast | falsifies |
|---|---|---|---|---|---|
| B-a | B2 fact supervision | `baselines/b2_report_fact.yaml` | report 1 + fact QA 1 (cap 2 / study) | B2 vs B1: visual sensitivity; fact accuracy on explicit negatives | a stream that moves neither sensitivity nor repair rates is dropped before Stage C |
| B-b | random-pair counterfactual | `baselines/cf_random_rank.yaml` | report 1 + fact QA 1 + rank 0.25 (`match: random`) | control of B-c: same image units, same updates | — |
| B-c | matched-pair counterfactual | `baselines/cf_matched_rank.yaml` | report 1 + fact QA 1 + rank 0.25 (`match: profile`, margin 1.0) | matched vs random; matched vs shuffled | **H5 fails** if matched ≈ random or ≈ shuffled, or the gain is explained by extra exposure |
| B-c′ | pair-shuffling control | `baselines/cf_shuffle_control.yaml` | as B-c with `match: shuffled` (same negatives, re-assigned) | label-preserving control of B-c | — |
| B-d | fixed-weight multitask | `baselines/b5_multitask.yaml` | report 1 + QA 1 + verification 0.5 + align 0.25 (group of 4); weights all 1.0 | B5 vs B2: do verification + alignment add anything | — |

### 3.2 Budget convention (pre-registered)

* **Equal report exposure (primary reference)**: every arm consumes the same
  report stream as B1 for E epochs; its extra streams are additive. Reference =
  the B1 snapshot after E epochs.
* **Equal optimizer updates (secondary reference)**: extra streams also add
  updates, so each arm is additionally compared with the B1 snapshot at its
  own step count. This needs B1 trained along a trajectory up to the longest
  arm (≈ 2.5 × E epochs with snapshots) — an extra cost the user may decline;
  if declined, the confound "more updates" is stated with every B-vs-B1
  contrast.
* **Equal image units** hold exactly for B-c vs B-b vs B-c′ (identical stream
  sizes), which is why H5 rests on that triangle and not on a comparison with
  B1.
* Composition measured by dry composition on the first 20,000 train studies
  (no training): B1 20,000 instances (1,250 steps); B2 38,642 (2,416 steps,
  **1.93 ×**); each counterfactual arm 43,642 (2,728 steps, **2.18 ×**); B5
  49,892 (3,119 steps, **2.49 ×**).

### 3.3 Compute per seed (order of magnitude; 1 epoch; extrapolated from Phase-2 smoke timing of ≤ 402 micro-batches — not a booking)

| run | instances / epoch (full split, extrapolated) | optimizer steps | time | peak VRAM |
|---|---|---|---|---|
| B1 (A2) | 145,471 | 9,092 | ≈ 25 h (3 epochs ≈ 75 h) | ≈ 10 GB |
| B6 (A3) | 145,471 | 9,092 | ≈ 21–25 h | ≈ 9 GB |
| B2 (B-a) | ≈ 281,000 | ≈ 17,600 | ≈ 47 h | ≈ 10 GB |
| cf_random / cf_matched / cf_shuffle (B-b, B-c, B-c′) | ≈ 317,000 incl. ≈ 36,000 two-image rank items | ≈ 19,800 | ≈ 60 h each | ≈ 18.4 GB |
| B5 (B-d) | ≈ 363,000 incl. ≈ 72,700 verification instances and ≈ 9,100 four-image align groups | ≈ 22,700 | ≈ 68–83 h | ≈ 22.3 GB |

Basis: 0.53–0.64 s per single-image instance (measured); a two-image rank item
assumed at 1.2 s and a four-image align group at 3.5 s (NOT measured in
isolation — the 183-micro-batch B5 smoke averaged 0.75 s). Stage B at one
epoch and ONE seed ≈ 295–310 h ≈ 12–13 card-days; the three seeds the formal
rows need ≈ 37–39 card-days, plus ≈ 1–2 h of evaluation per checkpoint. The
multi-image rows sit within 2 GB of the 24 GB limit (measured 22.3 GB), so B5
needs a card to itself and `group_size: 3` is the first fallback.

### 3.4 Statistics and Gate B

* Paired patient-clustered bootstrap of each contrast on the same facts /
  studies; Holm across the contrasts of the stage; Wilson intervals for single
  proportions; seeds 2026 / 1024 / 3407 reported as mean ± std.
* **Gate B → C**: every arm passes training sanity (finite losses, zero
  truncated samples, exposure audit equal to the plan, gradient on 238/238
  LoRA B tensors); arms that fail are recorded FAILED and excluded.

## 4. Stage C — repair matrix, formal H3 gate, router

| id | level | run | data | analysis | output |
|---|---|---|---|---|---|
| C-1 | L3 | transitions of every Stage-B arm against the B1 reference snapshot (states fixed on B1 at equal report exposure) | MIMIC val | repair R on the initially-wrong, damage D on the initially-right population, U = R − η·D, NetRepair, per state × arm; ICC and design effect reported | transition tables with clustered intervals |
| C-2 | L3 | formal gate | MIMIC val | `repair_matrix_analysis.formal_gate(min_gap, min_facts_per_cell, min_patients_per_cell, min_seeds = 3)` with the thresholds of §2.4; Holm; simultaneous paired permutation test | PASS / INSUFFICIENT_SAMPLE / NO_STABLE_DIFFERENCE |
| C-3 | — | decision | — | `recommend` | PASS → the fixed method that dominates, or a Phase-4 routing investigation; one arm first in every state → that fixed method; otherwise no router |

* The gate has no default sample size; a point estimate can never pass.
* If C-2 returns INSUFFICIENT_SAMPLE the options of R5 are applied in writing;
  the gate is never re-run on the same data with relaxed thresholds.
* **Trainable router: NOT part of Phase 3.** It is designed and implemented in
  Phase 4 only after C-2 = PASS and a separate approval (H4 / M5: matched-
  budget reverse routing as the falsification control). Until then the
  trainable router stays unimplemented (`AGENTS.md`).

## 5. Deferred — outside the three stages (kept visible, not scheduled)

| item | why deferred |
|---|---|
| M2 evidence-aware arms A–D (H1), arm E | need the human parser audit (E0); the masking arm also needs reliable clause spans |
| B3 alignment and B4 verification as standalone arms | Stage B compares them only inside B5; standalone arms would add two contrasts and ≈ 50–60 h each per seed |
| B7 fact-QA-only, `efb_*` combinations | optional controls; not required by any contrast above |
| Fact-conditioned generation arms A–F (H6) | needs predicted facts from a trained arm and independent labels for a real claim |
| IU X-ray external validity | no explicit-negative source; evaluation positives-only |
| RadGraph F1, GREEN | not integrated; GREEN would download a model (approval needed) |

## 6. What the user is asked to approve, in order

1. **Pilot (P0–P3)**: ≈ 4 h training + ≈ 14–15 h evaluation (+ ≈ 4–6 h with
   V-d) on one card; val only; no hypothesis claim.
2. **SESOI, power target and the R5 rule**, confirmed in writing before the
   pilot outcomes are analysed.
3. **Epoch budget E** (after P3) and the **budget convention** of §3.2
   (with or without the B1 trajectory for equal updates).
4. **Stage B scope and GPU allocation**: which of B-a … B-d are funded, how
   many seeds, which cards, for how long (§3.3).
5. **Commit of the Phase-2 freeze** before the first Phase-3 run.
6. If any deferred item is pulled in: a qualified reviewer for E0, and
   separate decisions on RadGraph / GREEN.

Hard stops unchanged: no full-dataset training, no formal pilot, no trainable
router, no commit or push without the user's explicit instruction.
