# Go/No-Go report — engineering readiness vs unverified science

## Implemented AND tested modules

| module | tests | status |
|---|---|---|
| data schemas / manifests / split audit | test_dataset, test_data_leakage | DONE (full manifests built, patient-disjoint ✓) |
| report parser / evidence rules | test_metrics (parser) | DONE (rule-based, honest-Unknown) |
| fact extractors + provenance + cache | test_fact_schema | DONE (smoke: 20 studies) |
| negative sampler (verification) | (via pair builder) | DONE (conservative verdicts) |
| collator + label masking | test_collator (incl. corrupted-logit invariance) | DONE |
| MedGemma backbone (7 interfaces) | test_model_forward (gpu tier) | DONE on the real 4B |
| LoRA settings A/B/C | test_gradient_flow + gpu tier | A verified end-to-end; B/C code-ready NOT_RUN |
| losses (report/fact/align/verify/multitask) | test_losses | DONE |
| trainer + checkpoint resume state | overfit smoke + state inspection | DONE (resume-identity NOT_RUN) |
| NLG / fact metrics | test_metrics | DONE (METEOR→METEOR caveat below) |
| CheXbert clinical metrics | test_metrics (binarised math) | code DONE; labeled-run NOT_RUN this round |
| probes + OOF guard | train_probe smoke | DONE (n=60 correctness) |
| image/oracle interventions, learning dynamics | unit tests | code DONE; full runs Phase 3 |
| routing (trivial + counting + gate) | test_router | DONE as stubs; trainable router ABSENT by design |

## Passed / failed / not-run summary

* Tests: **60 passed, 0 failed** (58 CPU + 1 real_tokenizer + 1 gpu).
* Smoke: B0 (MIMIC + IU), B1-overfit, M1, M3-feature+probe — all completed
  with real artifacts.
* NOT_RUN (deliberate, Phase-3 gates): B2–B5 full runs, B6/B7 full runs,
  M2, M4, M5, verify-head-in-graph, resume-identity on 4B, CheXbert labeled
  metric run, RadGraph/GREEN integration, grounding metrics (needs spatial
  annotation — out of protocol).
* Known issue: METEOR java stdio flaky in-script → marked `unavailable` with
  the raw error; fix item for Phase 3.

## Blocking issues

None for the authorised scope. (Assets all present; GPUs available under
one-run-one-card discipline.)

## Unverified scientific hypotheses

H1/H2/H3/H4 are ALL open. Smoke-scale observations that MOTIVATE but do not
establish them: 13.1 % of mention-facts (20-study sample) are
prior-image/unavailable (H1 shape); zero-shot references visibly contain
comparison/unchanged supervision; probe-vs-OOF gap on cardiomegaly shows
learning-state estimation needs the OOF guard.

## Recommended next commands (Phase 3, requires user approval)

```bash
# 1. full M1 (all facts, minutes):
python scripts/extract_facts.py --dataset mimic_cxr --split train
python scripts/run_motivation.py m1
# 2. B1 full SFT (~needs GPU-hours; approve budget/card first):
CUDA_VISIBLE_DEVICES=<free> python scripts/train.py -c configs/baselines/b1_report_sft.yaml
# 3. M3 at scale (raise --limit; then probes per condition):
CUDA_VISIBLE_DEVICES=<free> python scripts/run_motivation.py m3-features --limit 2000
# 4. M4 repair-matrix branches (Go/No-Go for H3) — spec in experiment_protocol.md
```

## Decision

**Engineering: GO** for Phase 3 (with the user's budget approval).
**Science: NO-GO claims so far** — nothing above is research evidence; the
H3 gate (`matrix_has_stable_differences`) blocks FactRoute routing until M4.
