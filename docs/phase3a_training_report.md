# Phase 3A training report — B1 baseline pilot, one epoch (Task E) (PILOT_ONLY)

Status: **PILOT_OBSERVED** — one run, one seed, 13.8 % of the official
training split. It calibrates the baseline; it is not evidence for any
hypothesis (H0–H6) and no checkpoint was selected. Every number below is read
from the run's own logs (`training_log.csv`, `training_summary.json`,
`run_meta.json`, snapshot files) by `scripts/phase3a_training_report.py`
(→ `<outputs_root>/phase3a/metrics/training_report.json`,
`figures/fig0_training.png`).

## 1. Run identity

| item | value |
|---|---|
| run | `mimic_cxr/b1_report_sft/seed2026_pilot_train_20k_seed2026`, card 2, 2026-12-02 08:25:46 → 11:40:26 UTC, exit code 0 |
| code | `70ebb78afb01ef2f01577553c105bb67a5355b36`, tree clean at launch (recorded in `run_meta.json` and the launch status file) |
| method | B1 = original report SFT, no auxiliary loss; stream `report_sft` only |
| data | `pilot_train_20k_seed2026.jsonl`, sha256 `7cc29c00…cda1` — 20,000 studies of 8,094 patients, official **train** split, frozen order |
| model | MedGemma 1.5 4B IT (local directory; base `config.json` sha1 `e7fd455ed9ac13bd`) |
| adapter | LoRA setting A, r 16, α 32, dropout 0.05, language-model q/k/v/o/gate/up/down projections; vision tower and projector not targeted |
| trainable parameters | 29,802,496 of 4,329,881,968 (0.688 %) |
| config | `configs/pilot/b1_pilot20k.yaml` (sha1 `25cd5084a0556414`; resolved hash `03ad7636b3b31735`) |
| seed | 2026 |
| precision / memory | bf16, gradient checkpointing, `sft_max_length` 896 |

Everything matches the preregistration (`docs/phase3a_preregistration.md`
§3); no hyper-parameter was changed during the run.

## 2. The preregistered monitoring list

| quantity | observed |
|---|---|
| loss (mean cross-entropy per instance over its supervised tokens) | first step 2.839; mean of steps 1–50 1.854; 251–300 1.048; 551–600 0.997; 876–925 0.973; mean of the last 50 steps 0.951; last step 0.910 |
| learning rate | peak 1e-4; linear warmup over 62 steps (5 %); cosine to ≈0 at step 1,250 — built for exactly this run's 1,250 steps (one epoch) |
| gradient norm before clipping | mean 1.160, median 1.101, maximum 5.730 (step 44, warmup); **1,090 of 1,250 steps (87.2 %) at or above the clip limit 1.0**; non-finite 0 |
| trainable parameters | 29,802,496 (0.688 % of 4.33 B); only the language model carries trainable tensors |
| supervised tokens | 1,507,015 in total; 1,205.6 per optimizer step; 75.35 per report; per step between 873 and 1,707 |
| image / report exposure | 20,000 images (one per study), 20,000 report instances, each seen once; 16 instances per optimizer step |
| GPU memory | peak allocated 10,716 MiB on one 24 GiB card |
| throughput | median 9.10 s per optimizer step (p5–p95 8.7–9.9 s) = 0.569 s per report instance; 1.72 instances per second |
| wall-clock | 11,641.9 s from process start to the last step (3.23 h); card time incl. start and final save 11,680 s = **3.24 GPU-h** of the ≈ 5 GPU-h budget |
| failed / skipped batches | 0 skipped, 0 truncated (max length never reached), no partial accumulation window |
| numerical stability | 0 non-finite losses, 0 non-finite gradient norms (the loop raises and ends the run on a non-finite loss; that did not happen) |
| snapshots | step 313 at 09:15:42, 625 at 10:03:42, 938 at 10:52:13, 1250 at 11:40:23 UTC, plus `ckpt_final` (identical adapter to step 1250) |

## 3. Loss, clipping and throughput by phase

| steps | lr multiplier used | mean loss | loss SD | mean pre-clip grad norm | steps at clip limit | s per step |
|---|---|---|---|---|---|---|
| 1–62 (warmup) | 0 → 61/62 | 1.744 | 0.563 | 2.108 | 100 % | 9.57 |
| 63–313 | 1.000 → 0.894 | 1.109 | 0.137 | 1.127 | 85.3 % | 9.38 |
| 314–625 | 0.893 → 0.541 | 1.025 | 0.114 | 1.088 | 78.2 % | 9.23 |
| 626–938 | 0.540 → 0.016 | 0.967 | 0.116 | 1.105 | 87.5 % | 9.30 |
| 939–1250 | 0.016 → 1.7e-6 | 0.959 | 0.113 | 1.127 | 94.9 % | 9.26 |

The first quarter (steps 1–313) averages 1.235 with SD 0.376 because it
contains the warmup and the initial descent. The learning rate written in the
log is the scheduler value **after** each step (the trainer calls
`scheduler.step()` after `optimizer.step()`): the multiplier applied by step 1
was 0 — that step changed no weight — and the one applied by step 1,250 was
1.7 × 10⁻⁶ of the peak.

Figure `<outputs_root>/phase3a/figures/fig0_training.png` (also copied to
`<figures_root>/phase3a/` at the end of Phase 3A): loss per step and 50-step
mean with the learning rate, pre-clip gradient norm with the clip limit,
supervised tokens per step, seconds per step; dashed lines mark the four
snapshot steps.

## 4. Snapshots (logged, never selected)

| snapshot | optimizer step | fraction of the epoch | adapter file | sha256 (first 16) |
|---|---|---|---|---|
| 0 % = pretrained model, no adapter | 0 | 0 | — | — |
| `ckpt_step313` | 313 | 25.0 % | `adapter_model.safetensors`, 119,280,712 B | `6f47a9db66d5c31b` |
| `ckpt_step625` | 625 | 50.0 % | same size | `d17ac3c86e646671` |
| `ckpt_step938` | 938 | 75.0 % | same size | `29cbbe06c3ab2f77` |
| `ckpt_step1250` = `ckpt_final` | 1,250 | 100 % | same size | `09b5e9e46380760b` |

Adapter-only snapshots (`adapter_config.json`, `adapter_model.safetensors`,
`snapshot.json` with `resumable: false`); the base model is never copied. The
snapshots are evaluation points fixed before the run (§ preregistration);
nothing in this report ranks them.

## 5. What the curves say, and what they do not

* The per-step loss is measured on each example the first and only time it is
  presented (one epoch), so it is a data-exposure curve on the training
  distribution, not a held-out loss and not the validation loss (the
  validation losses are in `docs/phase3a_visual_learning_dynamics.md`).
* Most of the drop happens early: from 2.84 to ≈ 1.05 within about 300 steps
  (≈ 4,800 reports); the remaining 950 steps lower the 50-step mean only from
  ≈ 1.05 to ≈ 0.95. The last quarter is flat (0.967 → 0.959 by phase means)
  while the learning rate decays to zero.
* The clip limit of 1.0 was binding in 87 % of the steps (all of them during
  warmup). This bounds the update norm at the learning rate; it was left as
  preregistered. It is an optimisation fact, not a training failure, but it
  means the effective step size was set by the clip for most of the run.
* Throughput was stable (9.2–9.6 s per step; the first seconds include the
  model load) and no batch was skipped, truncated or numerically unstable.
* One seed, one run: run-to-run variability is NOT_MEASURED.

## 6. Unit costs for the Phase 3B budget (input to Task K)

Measured on one RTX 4090 (bf16, gradient checkpointing, LoRA setting A,
batch 1 × 16): **0.569 s per single-image report instance**, 9.1 s per
optimizer step of 16 instances, 75.35 supervised tokens per report, peak
10.7 GiB. For 1,000 report instances that is ≈ 9.5 GPU-minutes; a full pass
over the 20,000-study pilot is 3.2 GPU-h. Two-image items and four-image
groups cost more per instance (Phase 2 smokes: 0.6–1.2 s and ≈ 3.5 s) and are
not re-measured here.

## 7. Artifacts

`<outputs_root>/mimic_cxr/b1_report_sft/seed2026_pilot_train_20k_seed2026/`
(`run_meta.json`, `training_log.csv`, `training_log.jsonl`,
`training_summary.json`, snapshots), `<outputs_root>/phase3a/logs/train_b1_pilot.{sh,log,status}`,
`<outputs_root>/phase3a/metrics/training_report.json`,
`<outputs_root>/phase3a/figures/fig0_training.png`.
