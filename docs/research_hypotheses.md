# Research hypotheses — falsifiable statements + experiment mapping

All four hypotheses are OPEN. Nothing below is treated as established.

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
* Experiments: M1 (built, smoke-run: 11/84 mention facts on a 20-study
  sample are prior-image/unavailable), M2 (PLANNED, Phase 3).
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
* Instrument: repair matrix M_{s,k} with damage rate + net repair, cluster
  bootstrap by study, equal-budget branches from one shared checkpoint.
* Gate: `repair_matrix.matrix_has_stable_differences` (min gap 0.05, min
  n 20) — implemented and unit-tested. **FactRoute full method is blocked
  until this gate passes.**
* Experiments: M4 (PLANNED, Phase 3) — the Go/No-Go experiment.

## H4 — State-aware supervision routing

* Claim: routing supervision by evidence state + learning state beats
  fixed multitask / random / reverse assignment.
* Prerequisite: H2 + H3 experimental support. Router design (14.2):
  w ∝ Σ_s p(s|i,f)(M − ηD), non-negative, calibration-split-only,
  Unknown-preserving; matched-budget reverse routing is the falsification
  control (M5).
* Status: PLANNED (Phase 4). Prohibited until the H3 gate passes.

## Negative-result discipline

Every failed prediction is recorded as such (NOT_RUN / FAILED markers);
see docs/go_no_go_report.md for current per-module status.
