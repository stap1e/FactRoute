# Experiment protocol

## Baselines (spec §8) — configs in configs/baselines/

| id | objective | status |
|---|---|---|
| B0 | zero-shot frozen MedGemma | RUNNABLE — smoke-run on 2 test samples |
| B1 | report SFT (Setting A LoRA) | RUNNABLE — smoke overfit 16 studies (Phase 1) |
| B2 | report + fact | CONFIG ONLY — Phase 3 |
| B3 | report + align | CONFIG ONLY — Phase 3 |
| B4 | report + verify | CONFIG ONLY — Phase 3 (verify head joins training graph) |
| B5 | fixed multitask | CONFIG ONLY — Phase 3 |
| B6 | text-only (language prior) | RUNNABLE (task=text_only) |
| B7 | fact-only (generative QA SFT) | RUNNABLE (task=fact_prediction) |

Fairness contract for B1–B5 (Phase 3): same split, same evaluation entry, same
model revision, same trainable-parameter scope and optimizer-update budget.

## Motivation experiments

* **M1 evidence availability** — BUILT. `scripts/run_motivation.py m1` after
  `scripts/extract_facts.py`. Measures availability only; sufficiency stays
  Unknown.
* **M2 evidence-filtered SFT** — PLANNED. Arms A–E with matched
  length/compute; training report SEQUENCES are rebuilt (not label-masking,
  which would still teacher-force the removed content).
* **M3 acquisition-utilization gap** — infrastructure BUILT (feature
  extraction, probes, OOF guard, image/oracle interventions, learning
  dynamics). Small-scale correctness runs authorised; full runs Phase 3.
* **M4 repair matrix** — PLANNED (Phase 3). Branches from ONE Report-SFT
  checkpoint; equal updates/pool/scope; cluster bootstrap; gate function
  implemented + tested.
* **M5 reverse routing** — PLANNED (Phase 5) after M4.

## Metrics (spec §16)

* NLG: BLEU-1..4, METEOR, ROUGE-L, CIDEr (pycocoevalcap — available).
* Clinical: CheXbert binarised micro/macro F1/P/R (checkpoint local;
  implementation `evaluation/clinical_metrics.py`, provenance recorded).
  RadGraph F1: package available on host, integration NOT_RUN yet → mark
  unavailable until wired. GREEN: not integrated (unavailable).
* Fact-level: condition F1, positive F1, omission, unsupported —
  report-reference AGREEMENT (not image truth), stated in every output.
* Learning-state: candidate failure rates, repair/damage/net-repair.
* Efficiency: trainable params, peak GPU MB, sec/report — logged per run.

## Seeds

Smoke/single runs: 2026. Final (Phase 4+): 2026 / 1024 / 3407, mean ± std.

## Run directory contract (spec §17)

`outputs/<dataset>/<method>/<seed>/<run_id>/`: run_meta.json,
predictions.jsonl (schema-checked), final_metrics.json, summary.md,
training_log.csv(+jsonl), checkpoints (ckpt_latest / ckpt_final with full
resume state). `scripts/build_result_tables.py` aggregates.
