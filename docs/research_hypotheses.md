# Research hypotheses — falsifiable statements + experiment mapping

All hypotheses are OPEN (H1–H4 of the original design; H0, H5, H6 added on
2026-12-01 by the hypothesis-driven task, which changed no existing commitment).
Nothing below is treated as established.

> Correction 2026-12-01: the M1 figure quoted earlier here (11/84, 13.1 %) came
> from the pre-review parser and is withdrawn; the same 20-study sample gives
> 16/84 (19.1 %) after the parser fix — smoke scale, not evidence for H1. The
> H3 "gate" parameters quoted earlier (min n 20) were a smoke threshold, not a
> scientific sample size; see H3 below.

## H0 — Text-dominated shortcut learning

* Claim to test: standard report SFT can improve report agreement without
  proportionally improving visual evidence utilization.
* Predictions: real-image report performance may improve during training;
  no-image or shuffled-image performance may also improve; target-specific
  visual sensitivity may remain unchanged or deteriorate.
* Instrument: M0 (`docs/visual_dependency_experiment.md`) across checkpoints:
  fact accuracy, visual contribution, target sensitivity on matched pairs,
  non-target disturbance, report metrics; a trained text-only baseline (B6) is a
  separate control.
* H0 FAILS if report SFT consistently improves target-specific visual
  sensitivity, independently verified visual recognition and robustness against
  language priors.
* Status: instrument implemented; NOT measured beyond smoke runs on 1 and 4
  val studies with two checkpoints (2026-12-01, engineering scale).

## H1 — Evidence-supervision mismatch

* Claim to test: part of the reference-report supervision cannot be judged
  from the model's actual inputs (prior-image / clinical-context facts),
  and uniform deterministic supervision on those facts pushes the model
  toward language priors and dataset correlations.
* Falsifiable prediction: a measurable fraction of mention-level facts has
  `required_evidence ∉ {current_image}` while `evidence_availability =
  unavailable` (M1), and evidence-filtered SFT (M2-B) changes behaviour
  relative to random-filtered/length-matched controls (M2-D/E) beyond seed
  noise.
* Experiments: M1 (built; post-fix smoke on a 20-study sample: 16/84 mention
  facts need evidence other than the current image — rule-based, unaudited
  parser, smoke scale); M2 (infrastructure ready: arms A–D and the blocked
  masking arm E, `configs/motivations/m2_*.yaml`; scientific use waits for the
  parser audit).
* H1 FAILS if: the unavailable-evidence fraction is negligible, or M2 arms
  are indistinguishable under cluster bootstrap.

## H2 — Acquisition-utilization gap

* Claim: the vision encoder may hold semantics the decoder fails to use;
  acquisition failure, utilization failure, expression failure are distinct.
* Instruments: independent probes (12.1), joint fact-level evaluation with
  CANDIDATE failure typing (12.2 — never confirmed causal types), image
  interventions with matched counterfactuals (12.3), oracle facts (12.4,
  diagnostic-only), learning dynamics (12.5).
* Experiments: M3 (infrastructure built; feature extraction + probe
  training smoke).
* H2 FAILS if: probe accuracy ≈ report-fact accuracy across conditions AND
  interventions show no correct-change surplus over chance.

## H3 — Supervision repair specificity

* Claim: different supervision signals repair different failure types.
* Instrument: repair matrix M_{s,k} with repair on the initially-wrong and
  damage on the initially-right population, paired patient-clustered bootstrap,
  equal-budget branches from one shared checkpoint
  (`analysis.repair_matrix_analysis`, `docs/repair_matrix_and_power_analysis.md`).
* Gate: the FORMAL gate `repair_matrix_analysis.formal_gate` (stated facts and
  patients per cell, several seeds, clustered 95 % lower bound of a utility
  gap). `routing.repair_matrix.matrix_has_stable_differences` is a smoke-scale
  check whose threshold (`smoke_min_n`) must be passed explicitly and is not a
  scientific sample size. **FactRoute full method is blocked until the formal
  gate passes; it has not been evaluated on real transitions.**
* Experiments: M4 (analysis infrastructure built; no arm trained beyond
  bounded smokes, no real transition table) — the
  Go/No-Go experiment. If one supervision type dominates across all states,
  the simpler fixed-weight method is the recommendation.

## H4 — State-aware supervision routing

* Claim: routing supervision by evidence state + learning state beats
  fixed multitask / random / reverse assignment.
* Prerequisite: H2 + H3 experimental support. Router design (14.2):
  w ∝ Σ_s p(s|i,f)(M − ηD), non-negative, calibration-split-only,
  Unknown-preserving; matched-budget reverse routing is the falsification
  control (M5).
* Status: PLANNED (Phase 4). Prohibited until the H3 gate passes.

## H5 — Counterfactual-style visual supervision

* Claim to test: matched positive-negative image pairs may encourage the model
  to respond to visual semantic differences rather than relying primarily on
  disease co-occurrence or linguistic priors.
* Predictions: matched-pair supervision improves target-specific visual
  sensitivity and performance on uncommon disease combinations relative to
  ordinary fact supervision and random-pair controls.
* Instrument: `docs/counterfactual_supervision_protocol.md` (explicit-negative
  pairs, ranking loss, random-pair and label-preserving pair-shuffling controls).
* H5 FAILS if the improvement disappears after controlling for labels, sample
  exposure, training budget and matching quality.
* Status: protocol and arms implemented; the ranking objective passed an
  isolated real-model forward + backward check for all three pairings and a
  64-study bounded run (2026-12-01, engineering scale — not evidence for H5);
  not trained beyond that.

## H6 — Fact–report decoupling

* Claim to test: separating medical fact prediction from report expression may
  reduce hallucinations and omissions.
* Predictions: reliable fact conditioning improves report factuality, and
  independently verified fact injection reveals recoverable expression errors.
* Instrument: fact-conditioned generation, arms A–F (`evaluation.
  fact_conditioned`): image, image + predicted facts, image + oracle facts
  (diagnostic only), predicted facts only, corrupted facts, verify-and-revise.
* H6 FAILS if fact conditioning produces no improvement, or propagated fact
  errors outweigh the corrected report errors.
* Status: implemented; not measured beyond a smoke.

## Negative-result discipline

Every failed prediction is recorded as such (NOT_RUN / FAILED markers);
see docs/go_no_go_report.md for current per-module status.
