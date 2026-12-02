# Phase 3A final decision — baseline calibration and visual semantic learning analysis (PILOT_ONLY)

Status: **PILOT_OBSERVED** for everything measured; one training run, one
seed (2026), one epoch on the 20,000-study pilot manifest (13.8 % of the
official training split); official **validation** split only (the test split
was never read); every reference is report-derived. **No hypothesis H0–H6
was tested, and none is supported or refuted by this pilot.** Nothing was
pushed.

Labels: **IMPLEMENTED** built; **ENGINEERING_VERIFIED** exercised and found
to behave as specified; **PILOT_OBSERVED** measured in the pilot;
**NOT_MEASURED** no instrument produced a number; **BLOCKED** a prerequisite
is missing; **NOT_SUPPORTED_BY_CURRENT_EVIDENCE** the evidence does not
carry the claim.

## 0. The question and the pilot-level answer

> Can text-dominated supervision teach a multimodal model to recognize
> visual medical semantics, rather than merely teach it to generate
> plausible medical language?

In this run, one epoch of standard report SFT (B1) changed the language side
of the model and did not raise any measured quantity of visual use. Full
validation population, pretrained model (0 %) against the end of the epoch
(100 %), paired by fact or by study, patient-clustered 95 % intervals:

| quantity | 0 % | 100 % | 0 % → 100 % |
|---|---|---|---|
| fact-QA accuracy, correct image (2,198 definite facts) | 0.848 | 0.851 | +0.003 [−0.014, 0.017] |
| accuracy with **no** image (same facts) | 0.517 | 0.646 | +0.129 [0.104, 0.153] |
| visual contribution V_t, no-image control (nats) | 1.022 | 0.372 | −0.649 [−0.748, −0.542] |
| accuracy-based image advantage, correct image minus no image | 0.331 | 0.205 | −0.126 [−0.160, −0.096] |
| matched-pair sensitivity S (323 pairs) | 0.427 | 0.286 | −0.142 [−0.370, −0.076] |
| pairwise discrimination, share of pairs with D > 0 | 0.817 | 0.830 | +0.012 [−0.154, 0.154] |
| teacher-forced report loss (1,131 studies) | 2.738 | 1.019 | −1.719 [−1.757, −1.682] |
| CheXbert macro F1 against the reference report | 0.345 | 0.250 | −0.095 [−0.128, −0.057] |
| mean confidence | 0.976 | 0.769 | — |

The model learned the corpus — report likelihood, label priors (it answers
YES far more often when there is no image), question style, a shorter report
style — and its use of the image did not grow: every visual-use measure is
lower at the end, or unchanged within wide intervals, on both populations
and under all three controls. That is the pattern the question describes as
"merely plausible language". It is one seed at 13.8 % of the data with
report-derived references, so it is an observation to be confirmed, not a
finding about text-dominated supervision in general — and it is not the
pattern H0 predicts in full, because H0 expects report agreement to improve;
here it fell.

## 1. What was done (Tasks A–K)

| task | status | evidence |
|---|---|---|
| A Phase 2 git freeze | IMPLEMENTED | `a3b0c27` (freeze commit); every Phase 3A run records a clean revision (§5) |
| B representative 20,000-study pilot manifest | IMPLEMENTED | `docs/phase3a_manifest_audit.md` (`pilot_train_20k_seed2026.jsonl`, sha256 `7cc29c00…cda1`) |
| C preregistration | IMPLEMENTED | `docs/phase3a_preregistration.md` with addenda A1–A6, each written before the analysis that depends on it |
| D B0 instrument calibration | PILOT_OBSERVED | `docs/phase3a_visual_learning_dynamics.md` §2 |
| E B1 pilot, one epoch, seed 2026, five snapshots | IMPLEMENTED, PILOT_OBSERVED | `docs/phase3a_training_report.md`; training at `70ebb78`, 3.24 GPU-h |
| F dynamics evaluation, fixed monitoring subset, controls, endpoints | PILOT_OBSERVED | dynamics doc §3–§5; seven evaluation runs, result cache under `<outputs_root>/cache/phase3a/` |
| G decomposition ΔA = ΔB + ΔV | PILOT_OBSERVED | dynamics doc §3.2, §4; identity residual ≤ 1e-12 on every contrast |
| H M3 chain, two checkpoints | PILOT_OBSERVED (frozen path ENGINEERING_VERIFIED; four of fourteen observations reliably typed) | `docs/phase3a_layerwise_probe_report.md` |
| I H3 statistical feasibility | planning conclusion from PILOT_OBSERVED inputs | `docs/phase3a_statistical_feasibility.md` |
| J independent visual evaluation (VinDr-CXR) | IMPLEMENTED as a plan; evaluation NOT_MEASURED / BLOCKED (no access, not downloaded) | `docs/phase3a_independent_visual_evaluation_plan.md` |
| K Phase 3B fair-comparison plan | IMPLEMENTED as a plan; nothing trained | `docs/phase3b_proposed_experiments.md` |
| instruments | ENGINEERING_VERIFIED | CheXbert label-batch invariance (0 of 15,834 × 14 statuses differ); B0 vs fresh step-0 adapter on the trained-checkpoint path (max |Δ| = 0.0, 8 of 8 generations identical); GPU test suite 3 passed |

## 2. The ten questions

| question | status | measured evidence | limitation | recommended next action |
|---|---|---|---|---|
| Does standard SFT improve report agreement? | PILOT_OBSERVED — **no** | CheXbert macro F1 0.345 → 0.250 (Δ −0.095 [−0.128, −0.057]), micro 0.539 → 0.424; macro recall 0.396 → 0.199. Paired on the monitoring subset with identical decoding batches: 0.357 → 0.246 (Δ −0.111 [−0.156, −0.064]). BLEU-4 0.090 → 0.068, METEOR 0.156 → 0.116, ROUGE-L 0.258 → 0.253, CIDEr 0.141 → 0.252. Length 57.0 → 27.9 words (reference 48.8). Teacher-forced loss 2.738 → 1.019. Post hoc: 8.5 % of the outputs stop after the examination header — AP / portable studies only (96 of 605 AP, 0 of 526 PA), 86 of the 96 with a positive finding in the reference; 36 % of the studies receive one of three stock texts; without the header-only studies the macro-F1 fall is −0.058 instead of −0.095 | agreement with the reference report, not image truth; CheXbert on 5 observations; one seed; one epoch on 13.8 % of the training split | treat report agreement as a guardrail, never as the objective; characterise the two generation failure modes on the cached outputs (CPU only) before any Stage-B arm; obtain independent image truth (the independent-evaluation question below) |
| Does standard SFT improve fact QA? | PILOT_OBSERVED — **no change** | accuracy 0.848 → 0.851 on 2,198 facts (Δ +0.003 [−0.014, 0.017]); monitoring subset 0.845 → 0.856 (Δ +0.012 [−0.013, 0.032]); per fact: 94 of 333 wrong answers repaired, 88 of 1,865 right ones damaged; confidence 0.976 → 0.769, ECE 0.130 → 0.094; UNCERTAIN never chosen | report-derived references; seed variability NOT_MEASURED; one epoch | keep fact QA as a primary endpoint for any Stage-B comparison, paired by fact, with seed replication |
| Does the visual contribution increase? | PILOT_OBSERVED — **no; it falls** | V_t 1.022 → 0.372 nats (no-image control; constant 0.927 → 0.285, random 1.484 → 0.420); probability units 0.373 → 0.188 (monitoring); accuracy-based image advantage 0.331 → 0.205 against no image (Δ −0.126 [−0.160, −0.096]), 0.254 → 0.192 against a constant image (Δ −0.062 [−0.089, −0.037]), 0.245 → 0.224 against a random image (Δ −0.021 [−0.044, −0.001]); ΔB ≫ ΔA in the first quarter (+0.888 against +0.351, monitoring) | log-likelihood units carry answer sharpness (hence the probability and accuracy supplements); controls are not counterfactuals; the decomposition is algebraic; one seed | report the decrease as observed; for Stage B use the accuracy-based advantage and pairwise discrimination as primary visual endpoints and V_t as secondary; study the prior-learning (YES recall without an image 0.40 → 0.59) as the descriptive mechanism |
| Does matched-image sensitivity increase? | PILOT_OBSERVED — **no** | 323 endpoint pairs: S 0.427 → 0.286 (Δ −0.142 [−0.370, −0.076]), D 3.31 → 0.90, pairwise discrimination 0.817 → 0.830 (Δ +0.012 [−0.154, 0.154]); 226 monitoring pairs: S 0.425 → 0.295, D 3.27 → 0.91, 0.814 → 0.832 | observational matches, not counterfactuals; 12 (endpoint) and 16 (monitoring) connected patient components; S and D scale with answer sharpness | nothing to build on; a counterfactual-supervision arm would need more pair diversity and its own gate (the counterfactual-supervision question below) |
| Is non-target disturbance controlled? | PILOT_OBSERVED — **no (reduced in magnitude with confidence softening, not controlled near zero)** | monitoring unchanged non-target mean |Δp(YES)|: matched opposite 0.187 → 0.154 (endpoint 0 %: 0.189), random 0.172 → 0.151, no image 0.470 → 0.246, constant 0.367 → 0.233; matched-opposite disturbance remains comparable to random-image disturbance (0.154 vs 0.151) while target sensitivity S falls (0.425 → 0.295) | matched-opposite clustered intervals are coarse/degenerate (12–16 components); scales with answer sharpness; observational pairs, one seed | report target discrimination D/S and matched-pair non-target disturbance jointly in Stage B; require selectivity gains rather than global confidence shrinkage |
| Is there a measurable utilization gap? | PILOT_OBSERVED at **candidate** level, four of fourteen observations | monitoring subset, linear probes on the projected visual representation decode cardiomegaly, edema, pleural effusion and pneumonia (validation AUROC 0.85, 0.88, 0.85, 0.79; shuffled labels ≈ 0.5); the pneumothorax probe is at chance (0.54). The vision tower and the projector are bit-identical at both checkpoints (ENGINEERING_VERIFIED), so these probes are one measurement. Among the 349 facts of the four observations — 0 %: 42 utilization-failure candidates (probe right, direct answer wrong), 31 acquisition-failure candidates, 38 conflicting, 238 decided and decodable; 100 %: 35 / 36 / 33 / 245. In the language model the layer-wise linear decodability of the four observations moves by −0.04 to +0.04 (mean −0.01; no layer gains consistently). The typing moves only through the direct answer (cardiomegaly: accuracy 0.78 → 0.85, utilization candidates 8 → 3) | both instruments share the report-derived reference; nine observations cannot be probed (too few rows of one class) and the pneumothorax probe is at chance; expression failures Unknown; one seed | hypothesis-generating only; a supply of explicit negatives (independent labelled source) is needed before any typing is used |
| Is there a measurable expression gap? | NOT_MEASURED | the report instrument (rule parser) is unaudited and, by preregistration, never the sole basis of a type; descriptive only: rule-parsed positive omission 0.458 → 0.688 | no audited parser, no human labels | parser audit on a human-labelled sample, then re-type from the cached reports (CPU only) |
| Is H3 statistically feasible? | overall effect **borderline**; state × supervision interaction **BLOCKED** on this population | 2,198 definite facts, 333 initially wrong; SESOI 0.10 needs 2,448 facts per arm at ρ = 0 (power 0.76 with what exists) and 3,478 under Bonferroni (0.56); the interaction needs ≥ 185 initially-wrong facts per arm and state at ρ = 0.5, against 31–36 acquisition-failure and 35–42 utilization-failure candidates in any state here | cross-arm ρ NOT_MEASURED; analytic approximation checked by a 40-draw simulation; candidate counts from one seed and the monitoring subset | the prespecified fallback applies: no M4, no lowered threshold, no test split, no router; recommend option 3 (+ 1 or 2) — §6 |
| Is an independent visual evaluation available? | BLOCKED / NOT_MEASURED | no independently labelled source on the host; plan written: VinDr-CXR, evaluation only, bounding boxes → observation labels, with its caveats (explicit negatives, PA-only vs MIMIC 52 % AP, possible pretraining overlap) | access needs PhysioNet credentialed approval and an authorised download; nothing downloaded | authorise the download (evaluation only), then preregister its protocol |
| Is B2 ready for a controlled comparison? | pipeline ENGINEERING_VERIFIED; the comparison NOT_SUPPORTED_BY_CURRENT_EVIDENCE yet | one epoch trained with snapshots, evaluation path verified end to end, unit costs measured (0.569 s per report instance, 9.1 s per step), fair-comparison plan with measured stream composition; but the B1 arm moved none of its visual endpoints, two generation failure modes are unexplained, and seed variability is unknown | one seed per arm; report-derived references | before B2: request authorisation for at least two more B1 seeds on the same manifest (≈ 3.3 GPU-h each) to estimate seed variability; the generation failure-mode analysis on the cached outputs; a preregistered comparison per the Phase 3B plan |
| Is counterfactual supervision ready? | BLOCKED (the H3 gate did not pass); arms ENGINEERING_VERIFIED at smoke scale only | the matched-pair instrument exists and was measured (row 4); the protocol's ranking objective passed an isolated forward + backward check and a 64-study bounded run in Phase 2; no counterfactual arm was trained in Phase 3A | — | nothing under the current authorisation; revisit only under a redesigned cohort (options 1 / 2) |

## 3. Compute accounting

| group | job (card) | GPU-hours | outcome |
|---|---|---|---|
| training | B1 pilot, one epoch, 1,250 steps (2) | 3.24 | kept |
| evaluation | B0 endpoint, first attempt: scoring, report loss and generation kept, CheXbert out of memory (1) | 1.62 | kept (result cache) |
| evaluation | monitoring evaluations of steps 313 / 625 / 938 (2) | 0.77 / 0.74 / 0.84 | OK |
| evaluation | endpoint evaluation of step 1,250 (2) | 1.72 | OK |
| evaluation | same-batch generation, pretrained model and step 1,250 (2) | 0.25 / 0.23 | OK |
| checks | GPU test suite, CheXbert label-batch invariance, B0 CheXbert re-run, consistency check — first attempt (crashed) and re-run (2, 1) | 0.02 + 0.01 + 0.01 + 0.02 + 0.08 | OK after one FAILED attempt |
| extraction | M3 features, pretrained model, 2,000 studies (1) | 3.30 | kept |
| extraction | M3 features, step 1,250, 2,000 studies (1) | 3.35 | kept |
| **total** | training | **3.24** | planning budget ≈ 5 GPU-h |
| **total** | evaluation, extraction and checks | **12.95** | planning budget ≈ 20 GPU-h |

Wall-clock spans of the status files under `<outputs_root>/phase3a/logs/`. Not in the table: a 16-study
cost benchmark before the first evaluation (≈ 0.03 GPU-h by its own timing
block; label `a3b0c27-dirty`, i.e. the Phase 3A tooling before its first
commit; it fed the budget estimates only) and the test-suite and dry runs
before the chain (a few minutes, one card each, not separately timed). At most
two cards (1 and 2) were in use at any time; no process of another project
was touched. Every measurement in this report comes from a run in the table.

## 4. Hard stops

| stop | respected |
|---|---|
| second training epoch | yes — one epoch, 1,250 steps, `training_summary.json` written once |
| B2 or other auxiliary-supervision training | yes — only B1 (report SFT) was trained |
| full-dataset training | yes — the frozen 20,000-study manifest only |
| multi-seed confirmatory experiments | yes — one seed |
| M4 treatment-arm training | yes — none |
| adaptive supervision routing | yes — no router exists (`factroute/routing/` untouched) |
| test-split evaluation | yes — validation only; every manifest and sheet is val or train |
| unapproved dataset downloads; GREEN downloads; changes to the data protocol | yes — nothing downloaded, protocol unchanged |
| Git push | yes — all commits local |
| external paid APIs | yes — none used |
| `experiments/RESULTS.md` confirmatory table | yes — not edited |

## 5. Deviations and provenance

Addenda A1–A6 of the preregistration record every deviation; none changed
a hyper-parameter, the data, the split use or a primary metric.

| addendum | what happened | effect on the results |
|---|---|---|
| A1 | the B0 endpoint run failed at its CheXbert step (one unbounded label batch, out of memory); labeler fixed before any post-training evaluation | none: scoring, report loss and generation were read from the cache unchanged; label batch shown to be invariant on the actual reports (0 of 15,834 × 14 statuses differ) |
| A2 | instrument checks: GPU suite, label-batch invariance, B0 vs a fresh step-0 adapter on the trained-checkpoint path | ENGINEERING_VERIFIED; the 0 % baseline and the trained checkpoints sit on one evaluation path (max |Δ| = 0.0, 8 of 8 generations identical) |
| A3 | another process was editing the shared tree; every GPU run started after 11:41 UTC executes from a pinned detached worktree | none; only analysis scripts, tests, docs and unused helpers differ between the run labels |
| A4 | the fixed 0.5 probe threshold is majority-biased; a cross-fitted threshold is reported next to it | none on the primary typing (both are reported); decided after step-0 outputs, before the final checkpoint's cache existed |
| A5 | post-hoc concentration block on the generated reports | descriptive; labelled `POST_HOC_DESCRIPTIVE` |
| A6 | analysis additions made after launch (same-batch generation runs, probability units, accuracy-based image advantage, abstention split, header-only exclusion), a superseded analysis run and a superseded states file | none on a primary metric; every addition is labelled a supplement or descriptive |

Revision labels of the artifacts (end-of-run labels from each artifact's own
metadata unless stated; all clean):

| artifact | revision label(s) | note |
|---|---|---|
| training, B1 pilot | `70ebb78` (clean at launch) | 08:25–11:40 UTC, card 2, seed 2026 |
| B0 endpoint evaluation | score / report loss / generation `70ebb78`; CheXbert in a re-run labelled `a76125a` | between the two labels the evaluation path differs only by the labeler chunking (invariant, A1) and an additive digest function the driver never calls |
| monitoring evaluations, steps 313 and 625 | `a76125a` | pinned worktree |
| monitoring evaluation, step 938 | started at `a76125a`, end label `2fba5a9` | worktree re-pinned during the run; evaluation path identical |
| endpoint evaluation, step 1,250; both same-batch generation runs | `2fba5a9` | |
| M3 feature extraction, pretrained model | launched `be12038` (shared tree, clean), end label `0ff8f07` | extraction path identical between the two |
| M3 feature extraction, step 1,250 | started `a76125a`, end label `2fba5a9` | extraction path identical between the two (`git diff` per file) |
| probes, pretrained model | `2fba5a9` (140 files) | |
| probes, final checkpoint | `70be143` (140 files) | probe-fitting code identical to `2fba5a9` |
| candidate types, both checkpoints | `70be143` | the first pretrained-model file was written at `43be5c7-dirty`; re-created identically from the clean revision (A6) |
| frozen-path verification | `b20e30a` | |
| CheXbert label-batch invariance | `0dd61be` | |
| B0 vs B1 step-0 consistency | `a76125a` | the first attempt (`0dd61be`) crashed on a wrong argument in its own script and was fixed |
| dynamics analysis | `b20e30a` | complete runs at `73be2af`, `9abf946`, `d458cc3` and `70be143` reproduce its numbers except for blocks added later and the figure layout (JSON files compared); the run at `6ea1a95` is superseded |
| feasibility | `b20e30a` | |
| 16-study cost benchmark | `a3b0c27-dirty` | engineering benchmark before the first Phase 3A commit; budget estimates only, no reported measurement |

Repository state at the end of Phase 3A: code at `b20e30a` plus the commits
that add these reports; working tree clean; `origin/main` (`790965f`) untouched
— nothing was pushed; the pinned worktree is removed after the last run.

## 6. Recommendations

1. **Accept the prespecified H3 fallback** (option 3: an *overall*
   supervision-effect analysis, no selective-repair claim; option 1 — a
   separately authorised patient-disjoint cohort — only if a selective-repair
   claim is still wanted, or option 2, a reduced taxonomy). No M4 training, no
   lowered threshold, no test split, no router.
2. **Obtain independent image truth before any further claim about visual
   semantics.** Authorise the VinDr-CXR evaluation-only download and
   preregister its protocol; until then every "correct" in Phase 3A means
   "agrees with the report".
3. **Before any B2 comparison:** (a) authorise at least two more B1 seeds on
   the same manifest to estimate the seed variability of the endpoints; (b) analyse the
   two generation failure modes from the cached outputs; (c) preregister the
   comparison with the accuracy-based image advantage, fact QA and pairwise
   discrimination as the primary visual endpoints.
4. **Audit the rule parser on a human-labelled sample** if expression
   failures are ever to be typed; until then the parser's rates are
   descriptive only.
5. **H0–H6 remain unvalidated.** The router stays prohibited by
   `AGENTS.md`; the Phase 3B plan is a plan.
