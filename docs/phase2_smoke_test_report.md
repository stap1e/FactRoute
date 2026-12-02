# Phase-2 smoke test report (2026-12-01)

What was actually executed in the hypothesis-driven task, with the commands,
the GPU cards used, sample counts, optimizer steps, outcomes, the failures
that occurred, and where the artifacts are. Everything here is **engineering
evidence**: bounded smoke tests on tiny samples. None of it is a scientific
result, none of it enters `experiments/RESULTS.md` (still empty by design).

Repository state: HEAD `30a6d1f` with uncommitted changes (recorded as
`30a6d1f-dirty` in every `run_meta.json`). Nothing was committed.

## 1. Environment and GPU discipline

* conda `rg`: python 3.10.20, torch 2.11.0+cu126, transformers 5.8.0, peft
  0.19.1. 8 × RTX 4090 24 GB shared with other projects.
* Every run pinned ONE card that showed 0 MiB in use at launch (cards 0, 2, 3,
  6, 7 were used at different times). No process of another project was
  touched. One process of this session (an M0 run on card 3 whose shell had
  been stopped) outlived its shell and was terminated by hand.
* Model: MedGemma 1.5 4B IT, LoRA setting A (29,802,496 / 4,329,881,968
  trainable), 238 LoRA tensors per side.
* Data: MIMIC-CXR train for anything with gradients, MIMIC-CXR val for
  inference. The test split was never used for training or selection. The
  model did touch it: `m3-layers` extracts train, val AND test, so the
  2-study extraction (`--limit 2 --reports`) generated a report for each of
  the first 2 test studies, and the 40-study extraction read the first 40
  test studies, whose rows the 8 plumbing probes scored once
  (`docs/layerwise_probe_40study_smoke_results.md` §5). No test number
  informed any choice. An earlier version of this report said "never used";
  that was wrong and is corrected here (2026-12-02).
* Logs: `<outputs_root>/logs/phase2/` (one file per run plus the queue
  scripts and their status files).

## 2. Tests

```bash
python -m pytest -m "not gpu and not real_tokenizer"   # 219 passed (86 s)
python -m pytest -m real_tokenizer                     # 1 passed
CUDA_VISIBLE_DEVICES=<idle> python -m pytest -m gpu    # 2 passed (56 s)
```

222 passed / 0 failed (119 at handover). The GPU tier covers a real forward, LoRA
injection and an adapter round trip, whole-candidate sequence scoring, hidden
states with a verified question span, text-only generation, a two-row image
batch, and the refusal to extract probe features from a trainable backbone.

### 2.1 Freeze re-run (2026-12-02, UTC)

Each suite run on its own with `-p no:cacheprovider`, under a `strace` trace
of every `open` / `openat` call:

| suite | command | started | result | exit code |
|---|---|---|---|---|
| CPU | `python -m pytest -m "not gpu and not real_tokenizer" -p no:cacheprovider -q` | 05:39:45 | **219 passed**, 3 deselected, 0 failed (176 s under strace) | 0 |
| tokenizer | `python -m pytest -m real_tokenizer -p no:cacheprovider -q` | 05:43:29 | **1 passed**, 221 deselected, 0 failed (18 s) | 0 |
| GPU | `CUDA_VISIBLE_DEVICES=0 python -m pytest -m gpu -p no:cacheprovider -v` | 05:44:08 | **2 passed**, 220 deselected, 0 failed (70 s) | 0 |

Total 222 passed / 0 failed / 0 errors / 0 skipped.

**No test depends on stale outputs or caches.** Static scan: the tests write
checkpoints only under pytest's `tmp_path`. Dynamic check over the three
traces (67,663 open events: 28,496 + 17,575 + 21,592): 0 opens under the
`/data` outputs root, 0 `.npz`
files, 0 processed-data files. The only contact with the repository's
`outputs/`, `data/` and `experiments/` directories is pytest listing those
directories while collecting (19 + 6 + 7 directory opens per suite, no file
read). The
tokenizer suite reads the model directory's `tokenizer.json`,
`tokenizer_config.json`, `preprocessor_config.json`, `processor_config.json`,
`chat_template.jinja`, `config.json`; the GPU suite additionally reads
`generation_config.json`, the two `model-0000*-of-00002.safetensors` shards
and `model.safetensors.index.json`. Nothing was written inside the repository
except `__pycache__`.

## 3. CPU runs on real data

| command | outcome | artifact |
|---|---|---|
| `scripts/prepare_mimic.py` | 148,832 studies; explicit-negative source covers 148,832; 0 contradicting cells; official split all match | `data/processed/mimic_cxr/` (sha1 `221efefe…`), `label_source_audit.json` |
| `scripts/prepare_iu.py` | 2,955 studies, all two-image | `data/processed/iu_xray/` (sha1 `4cf403a2…`) |
| `scripts/audit_labels.py --dataset mimic_cxr --parser-audit 4000` | label provenance + eligibility; parser check | `<outputs_root>/metrics/label_semantics_audit_mimic_cxr.json` |
| `scripts/audit_labels.py --dataset iu_xray --parser-audit 2069` | no explicit-negative source: 0 NO targets | `label_semantics_audit_iu_xray.json` |
| `scripts/prepare_parser_audit.py --dataset mimic_cxr --studies 4000 --n 100` | 100 mentions (50 negated / 40 present / 10 uncertain), reviewer columns empty, PENDING | `<outputs_root>/parser_audit/parser_audit_sample_seed2026.{csv,json}` |
| M2 survey (4,000 train reports) | arm B would remove 1,856 comparison-only sentences, drop 0 findings | `<outputs_root>/metrics/m2_transform_survey_4000_train.json` |
| pair validity (400 train studies, all observations) | 97 pairs per pairing, 0 same-patient, 0 cross-split | (printed; see `docs/counterfactual_supervision_protocol.md` §2) |
| power plan | 8 scenarios × 15 points + 3 simulation checks | `<outputs_root>/metrics/m4_power_plan.json` |

## 4. Real-model isolated objective checks

`scripts/check_objectives.py` — each objective ALONE through forward + backward
(artifacts `<outputs_root>/metrics/objective_checks_20261201-*.json`):

| run | studies | objective | loss | peak GPU | lora_B with grad | frozen with grad | result |
|---|---|---|---|---|---|---|---|
| 142520 | 16 | b1 report_sft | 2.793 | 9,536 MB | 238/238 | 0 | PASS |
| | | b2 fact_qa | 0.180 | — | 238/238 | 0 | PASS |
| | | b2 report | 2.361 | — | 238/238 | 0 | PASS |
| | | b6 text_only | 2.182 | — | 238/238 | 0 | PASS |
| | | b7 fact_prediction | 0.0017 | — | 238/238 | 0 | PASS |
| 152549 | 64 | cf_matched_rank rank_cf | 2.375 | 17,913 MB | 238/238 | 0 | PASS |
| | | cf_random_rank rank_cf | 0.500 | 17,942 MB | 238/238 | 0 | PASS |
| | | cf_shuffle_control rank_cf | 2.375 | 17,943 MB | 238/238 | 0 | PASS |
| 152926 | 64 | b3 align | 1.398 | 21,954 MB | 238/238 | 0 | PASS |
| | | b5 align | 1.010 | 21,944 MB | 238/238 | 0 | PASS |
| | | b5 verification | 5.482 | 9,318 MB | 238/238 | 0 | PASS |
| 154113 | 64 | b4 verification | 5.214 | 9,319 MB | 238/238 | 0 | PASS |

In the first run one optimizer step was also taken per objective: `lora_A`
carries no gradient before it (LoRA's B is initialised to 0) and 238/238 after
it. Failed attempts that led to fixes are in §8.

## 5. Bounded training smokes (card 2 unless noted)

`scripts/train.py`, LoRA setting A, batch 1; `--overfit N` forces accumulation 1
and 3 epochs on the first N studies.

| config | studies | instances (per stream) | optimizer steps | loss first → last | peak GPU | note |
|---|---|---|---|---|---|---|
| `b1_report_sft` `--overfit 16` | 16 | 16 report | 48 | 3.311 → 0.338 | 9,962 MB | the original pipeline, no regression (card 7) |
| `b2_report_fact` `--overfit 16` | 16 | 16 report + 16 fact QA (YES 11, UNCERTAIN 5) | 96 | 2.475 → 0.184 | 9,960 MB | QA 2.475 → 0.184; report 2.088 → 0.585 |
| same, `--resume ckpt_final` | 16 | 32 | 96 | — | — | resumed at step 96, zero extra steps |
| `b7_fact_only` `--overfit 16` | 16 | 16 fact QA | 48 | 2.647 → 0.005 | 9,565 MB | |
| `b6_text_only` `--overfit 16` | 16 | 16 text-only | 48 | 3.332 → 0.565 | 9,100 MB | no image tokens |
| `b4_report_verify` `--overfit 16` | 16 | 16 report + 16 verification | 96 | 2.630 → 0.281 | 9,960 MB | verification 6.374 → 0.020 |
| `cf_matched_rank` `--limit 64` | 64 | 64 report + 64 QA (YES 35 / NO 16 / UNCERTAIN 13) + 6 rank | 25 (402 micro) | 1.749 → 0.437 | 18,431 MB | rank 2.375 → 0.0 over 12 steps that held a pair |
| `b5_multitask` `--limit 24` | 24 | 24 report + 24 QA + 12 verification + 1 align group (4 studies) | 11 (183 micro) | 2.763 → 0.893 | 22,254 MB | four streams in one run; fixed weights |
| `b3_report_align` `--limit 16` | 16 | 16 report + 2 align groups | 3 (54 micro) | 2.415 → 2.291 | 22,281 MB | align 0.989 → 0.966 |
| `m2_b_evidence_removal` `--overfit 16` | 16 | 16 report | 48 | 3.079 → 0.212 | 9,861 MB | 9 comparison-only sentences removed in 7 studies, 10 mixed kept, 0 findings dropped |
| `m2_e_token_masking` `--overfit 4 --allow-unaudited-spans` | 4 | 4 report | 12 | 2.373 → 0.905 | 9,767 MB | plumbing: no removable sentence among the first 4 studies (weights all 1) |
| `m2_e_token_masking` `--overfit 8 --allow-unaudited-spans` | 8 | 8 report | 24 | 2.624 → 0.409 | 9,793 MB | plumbing (card 7): 1 study, 2 masked sentences, 35 masked tokens |
| `m2_e_token_masking` `--overfit 4` (no opt-in) | 4 | — | — | — | — | refused: `BLOCKED: the token-masking arm needs reliable span mapping…` (as required) |

Every run: 0 truncated samples, finite losses, non-zero gradient norms at
every step. `run_meta.json` of each run records the exposure per stream, the
QA answer distribution, the stream weights, and (M2) the transformation audit
(`report_source_audit.json` next to the run).

## 6. Bounded inference smokes (card 7 unless noted)

| command | sample | outcome | artifact |
|---|---|---|---|
| `run_motivation.py m0 --limit 1 --no-generate --no-report-loss` (card 3) | 1 val study | 8 conditions, 79 s | `m0/mimic_cxr/val/20261201-140311` |
| `run_motivation.py m0 --limit 4 --adapter base --adapter step48=<16-study overfit adapter> --max-new-tokens 96` | 4 val studies × 2 checkpoints | 8 conditions, 195 records per checkpoint, 5 matched pairs, report generation and reference loss; 212 s + 245 s | `m0/mimic_cxr/val/20261201-152440` |
| `run_motivation.py m3-layers --limit 2 --reports` | 2 studies / split | 203 feature arrays + generated reports | `probes/features_mimic_cxr_layers_61d883ba545b.npz` |
| `run_motivation.py m3-layers --limit 40 --no-question-features` | 40 studies / split | 108 feature arrays | `probes/features_mimic_cxr_layers_26e252990c3d.npz` |
| `scripts/train_probe.py` on the 40-study cache (CPU) | pneumonia, edema × 4 features (`vision`, `projected`, `lm_imageTokens@0.5`, `@1.0`) | full report path with controls; eligible rows train / val / test 7 / 7 / 7 (pneumonia) and 5 / 12 / 7 (edema); metrics `null` with a reason where a class is missing | `probes/probe_<condition>_<feature>_linear.json` (8 files, 16:05:09–16:05:51 UTC) |
| `run_motivation.py factgen --limit 2` | 2 val studies | arms A–F, 57 s | `factgen/mimic_cxr/val/20261201-153448` |
| `scripts/evaluate.py -c b0_zero_shot.yaml --split val --max-samples 4 --clinical` | 4 val studies | generation at batch size 4 + CheXbert labeler; exit 0 | `mimic_cxr/b0_zero_shot/seed2026/20261201-153913` |
| `scripts/evaluate.py -c b7_fact_only.yaml --split val --max-samples 8` | 8 val studies, 27 instances | sequence-scored YES / NO / UNCERTAIN (YES 16, NO 7, UNCERTAIN 4), 0.39 s / instance | `mimic_cxr/b7_fact_only/seed2026/…` |
| `scripts/evaluate.py -c b6_text_only.yaml --split val --max-samples 4` | 4 val studies | text-only generation, 0 images per prediction | `mimic_cxr/b6_text_only/seed2026/…` |

The exact probe numbers of that run — per-class support of all 14
observations, probe metrics, baselines, every undefined metric with its
reason, and why they support no conclusion — are in
`docs/layerwise_probe_40study_smoke_results.md`.

## 7. What the smokes showed about the pipeline

* Every training stream — report, fact QA, text-only, verification, ranking,
  alignment, evidence-weighted report — runs on the real 4B model with finite
  losses and per-stream logging; resume works on the interleaved B2 list.
* B2/B7 on the first 16 train studies contain no NO target: these studies have
  no explicit negative (consistent with the label audit). Balanced sampling
  needs a larger pool; on 64 studies the QA stream holds YES 35 / NO 16 /
  UNCERTAIN 13.
* The alignment group of 4 studies runs at 21.9–22.3 GB: close to the 24 GB
  limit. `group_size: 3` is the first thing to try on a busier card.
* The rank stream's hinge went from 2.375 (identical to the isolated check) to
  0 within the bounded run — the objective trains.
* The verification text-shortcut ceiling is now reported separately: 0.5 for
  the definite claims (only the image decides them) and 1.0 for the change
  statements (INSUFFICIENT by construction, decidable from text).

## 8. Failures that occurred, and what they changed

| symptom | cause | fix |
|---|---|---|
| pairs joined two studies of one patient (validator) | no patient exclusion in `build_pairs` | excluded; regression test with a same-patient negative as the only perfect match |
| ranking forward OOM at 24 GB | frozen SigLIP kept activations under gradient checkpointing for a backward that cannot reach it; four rows in one forward | setting A runs the vision tower and projector under `no_grad`; one row per forward when the graph is kept |
| align forward: CPU/CUDA device mismatch | image-token mask built on CPU | built on the device |
| question-token span off by one | span counted from tokenised pieces; the image placeholder tokenises to one token more on its own than in context | span located in the real token ids, must occur exactly once |
| batched generation failed (batch of 4) | my own text-only fix flattened the nested image list | nested list kept; None only when no row has an image; two-row case added to the GPU test |
| layer caches with different contents shared one file (40 studies overwrote 2) | cache key lacked the extraction scope | scope (limit, question features, reports) is part of the key; overwrite warning; both caches regenerated |
| M2 arm E refused by its own round-trip check | the check decoded several masked sentences in one go (concatenated without separator) | each masked sentence verified on its own; 64 real studies, 344 masked tokens, 0 blocked with the real tokenizer |
| M2 arm B dropped available findings | whole-sentence rule on unavailable evidence | only comparison-only sentences are removed; mixed sentences kept (`docs/m2_evidence_filtering.md`) |
| NaN in the alignment loss when a non-positive pair is forbidden | `-inf * 0` in the masked sum | non-positive entries zeroed before summing |
| a "simultaneous" bootstrap tested nothing (p ≈ 0.5 by construction) | it resampled without a null | replaced by a paired permutation test (arm labels permuted within clusters) |
| M0 target-specific conditions inflated their accuracy | non-target records counted | accuracy and visual contribution on the target only |
| report-loss increase had the wrong sign | condition and reference swapped | fixed, tested |
| a stale M0 process kept card 3 after its shell was stopped | the shell, not the process, was killed | process terminated by hand; later queues run one process per step |
| verification text-shortcut ceiling measured on a small sample | a tiny sample repeats no claim text | measured on the claim population, split by claim type |

## 9. Artifact locations

`<outputs_root>` = the `outputs_root` key of `configs/paths.yaml` (host
paths live only there):

* runs: `mimic_cxr/<method>/seed2026[_overfit N | _limit N]/` (run_meta.json,
  training_log.csv / .jsonl, training_summary.json, ckpt_latest, ckpt_final;
  M2 runs also `report_source_audit.json`)
* inference: `m0/mimic_cxr/val/<run id>/`, `factgen/mimic_cxr/val/<run id>/`
* metrics: `metrics/objective_checks_*.json`, `label_semantics_audit_*.json`,
  `m2_transform_survey_4000_train.json`, `m4_power_plan.json`
* probes: `probes/features_mimic_cxr_layers_*.npz`, `probes/probe_*.json`
* parser audit: `parser_audit/parser_audit_sample_seed2026.*`
* logs: `logs/phase2/` (per-run logs, `queue_*.sh`, `queue_*.status`)

The repository's historical `outputs/` (2026-11-24) was not used and not
deleted.

## 10. Final status table

Implemented = code and unit tests exist; Unit tested = on CPU stand-ins;
Real-model smoke = executed on the 4B within this task; Scientific status =
what may be claimed.

| component | implemented | unit tested | real-model smoke | scientific status | blocker |
|---|---|---|---|---|---|
| Label semantics | IMPLEMENTED | PASS | PASS (audits on both datasets; used by every run) | NOT_TESTED as a hypothesis | parser human audit PENDING; labeler `0.0` precision unaudited |
| M0 visual dependency | IMPLEMENTED | PASS | PASS (1 + 4 studies × 2 checkpoints) | NOT_TESTED (H0 open) | scale; trained checkpoints |
| M1 evidence audit | IMPLEMENTED (inherited) | PASS (inherited) | PASS (20 studies, 2026-11-25) | BLOCKED | parser human audit |
| M2 filtering | IMPLEMENTED | PASS | PASS (arm B trained, arm E plumbing) | BLOCKED (H1 open) | parser human audit; clause-level spans for masking |
| M3 layer-wise probes | IMPLEMENTED | PASS | PASS (caches of 2 and 40 studies per split; 8 plumbing probes, re-fitted with 0 differing fields on 2026-12-02) | NOT_TESTED (H2 open) | scale (5–12 eligible training rows); direct fact answer and question tokens not extracted at the 40-study scope; parser audit for the report-derived codes |
| B0 | IMPLEMENTED (inherited) | PASS (inherited) | PASS (batch-4 + CheXbert, 4 studies) | PENDING_APPROVAL | — |
| B1 | IMPLEMENTED (inherited) | PASS | PASS (isolated check + 16-study overfit) | PENDING_APPROVAL | full run |
| B2 | IMPLEMENTED | PASS | PASS (isolated check, overfit, resume) | PENDING_APPROVAL | full run |
| B3 | IMPLEMENTED | PASS | PASS (isolated check, 16-study run) | PENDING_APPROVAL | full run; 22 GB peak |
| B4 | IMPLEMENTED | PASS | PASS (isolated check, 16-study run) | PENDING_APPROVAL | full run |
| B5 | IMPLEMENTED | PASS | PASS (isolated check, 24-study run) | PENDING_APPROVAL | full run; 22 GB peak |
| B6 | IMPLEMENTED | PASS | PASS (overfit, text-only eval) | control only | — |
| B7 | IMPLEMENTED | PASS | PASS (overfit, sequence-scored eval) | PENDING_APPROVAL | full run |
| Counterfactual ranking | IMPLEMENTED | PASS | PASS (isolated checks × 3 pairings, 64-study run) | NOT_TESTED (H5 open) | full runs of the arms |
| Fact-conditioned generation | IMPLEMENTED | PASS | PASS (2 studies, arms A–F) | NOT_TESTED (H6 open) | scale; independent labels |
| CheXbert | IMPLEMENTED (inherited) | PASS (inherited) | PASS (4 studies) | usable | — |
| RadGraph | NOT_IMPLEMENTED | — | NOT_RUN | BLOCKED | integration (package, Java and checkpoint are on host) |
| GREEN | NOT_IMPLEMENTED | — | NOT_RUN | BLOCKED | evaluator model would be downloaded: approval needed |
| Independent visual evaluation | IMPLEMENTED (interface) | PASS | NOT_RUN | BLOCKED | no independent image-level annotation on this host |
| M4 repair matrix | IMPLEMENTED (analysis) | PASS | NOT_RUN | NOT_TESTED (H3 open) | no arm trained |
| H3 scientific gate | IMPLEMENTED | PASS | NOT_RUN | NOT PASSED (never evaluated) | transitions, several seeds, pilot for power |
| Trainable router | NOT_IMPLEMENTED (by design) | PASS (refusals) | NOT_RUN | PROHIBITED | formal H3 gate |

## 11. Reproduce

The exact commands are in `logs/phase2/queue_*.sh` (each `step` line is one
command with its card). Representative calls:

```bash
python scripts/prepare_mimic.py && python scripts/audit_labels.py --dataset mimic_cxr --parser-audit 4000
CUDA_VISIBLE_DEVICES=<idle> python scripts/check_objectives.py -c configs/baselines/b5_multitask.yaml --limit 64 --batch 1 --steps 0
CUDA_VISIBLE_DEVICES=<idle> python scripts/train.py -c configs/baselines/b2_report_fact.yaml --overfit 16
CUDA_VISIBLE_DEVICES=<idle> python scripts/run_motivation.py m0 --dataset mimic_cxr --split val --limit 4
CUDA_VISIBLE_DEVICES=<idle> python scripts/run_motivation.py m3-layers --dataset mimic_cxr --limit 40 --no-question-features
CUDA_VISIBLE_DEVICES=<idle> python scripts/evaluate.py -c configs/baselines/b0_zero_shot.yaml --split val --max-samples 4 --clinical
```

## 12. Not run (authorisation boundary)

Full-dataset training; formal multi-arm training; hypothesis-validation
pilots; hyper-parameter searches; any test-split evaluation
(`evaluate.py --split test`, M0 or fact generation on test — the only test
contact is the plumbing read in §1); a second backbone; a trainable router;
the H3 gate on real transitions; RadGraph and GREEN; the human parser audit.

## 13. Freeze audit (2026-12-02)

Read-only audit of the frozen state; no training, no Phase-3 run, no commit.
Full details: probes in `docs/layerwise_probe_40study_smoke_results.md`,
repository in `docs/phase2_repository_audit.md` §9. The audit's scripts
(hard-coded paths), the re-fitted probe files, the pytest logs and the
open-trace summary are archived under
`<outputs_root>/logs/phase2/freeze_audit_20261202/`.

### 13.1 Tests

§2.1: CPU 219 passed, tokenizer 1 passed, GPU 2 passed — 222 / 0 failed, exit
code 0 for each suite; no test reads an output directory or a cache.

### 13.2 The 40-study cache and its probes

| check | result |
|---|---|
| 2-study and 40-study keys differ | PASS — `61d883ba545b` vs `26e252990c3d`, only `scope` differs; both reproduced with the current code |
| metadata records the extraction scope | PASS — `scope {limit_per_split: 40, question_features: false, reports: false}`, per-split study counts, depth → layer mapping, label markers, code state |
| no stale cache reused | PASS — cache written 16:03:24 after the last code change (16:00:19); probes written 16:05:09–16:05:51 name that cache; re-fitting from it on 2026-12-02 gives 0 differing fields in all 8 files; all 1,680 cached label markers equal the current label code |
| probes executed after the regeneration | PASS — timeline from `logs/phase2/queue_h.status` and file times |
| train / val / test counts reported separately | PASS — pneumonia 7 / 7 / 7, edema 5 / 12 / 7 eligible rows |
| per-class support reported | PASS — 14 observations × 3 splits (positive / explicit negative / masked) |
| majority-class, class-prior, shuffled-label baselines present | PASS — in all 8 files (shuffled-label control undefined for edema, stated) |
| undefined metrics stay explicit | PASS — `null` + reason under `undefined` |
| no scientific conclusion drawn from the sample | PASS — H2 stays NOT_TESTED; nine reasons listed in the dedicated report §7 |

Not measured at this scope: direct fact answer, question-token stage,
generated reports, `lm_imageTokens@0.25` / `@0.75` probes, consolidation.

### 13.3 GPU state at freeze — 2026-12-02 05:59:44 UTC

| card | memory used | utilisation | process | owner |
|---|---|---|---|---|
| 0, 1, 2, 3, 4, 7 | 0 MiB / 24,564 MiB | 0 % | none | — |
| 5 | 17,357 MiB | 94 % | PID 1775676, `envs/new/bin/python semi/experiments/train_u_gain.py` (working directory = that project's), started 05:44:29 | another project; not touched |
| 6 | 17,357 MiB | 94 % | PID 1705944, same script, started 01:23:00 | another project; not touched |

* Processes owned by this task: **none**. No Python process of the `rg`
  environment is alive; no process of this task holds GPU memory.
* GPU use of the audit itself: the GPU test suite on card 0 (05:44:08, 73 s;
  card 0 at 0 MiB immediately afterwards). Cards 5 and 6 were busy throughout
  and were never selected.
* The two processes on cards 5 and 6 belong to the user's other project
  (environment `new`). The card-5 process changed during the audit (PID
  1693763 → 1775676 at 05:44:29; same command line, same parent process). The
  kernel log shows no OOM-kill and no NVRM Xid event on 2026-12-02 and the
  host had 457 GB of RAM available, so nothing points at this audit's card-0
  test run; the cause belongs to that project and was not investigated.
  Nothing was signalled to any process.

### 13.4 Repository state

Branch `main` at `30a6d1f`; 41 modified tracked files (+2,006 / −313) and
54 new files (95 paths); nothing staged, no stash, one worktree; `git diff
--check` exit 0. Host paths were removed from the two Phase-2 reports (they
now point at `configs/paths.yaml`). Weights, caches, logs and data are all
under ignored paths. Source annotations are unchanged. No commit, no push.
Resolution in the Phase 2 freeze commit (2026-12-02): `configs/paths.yaml`
untracked and ignored, tracked template `configs/paths.example.yaml`, host
paths in the tracked documents replaced by placeholders; the hash is recorded
in `docs/phase3a_preregistration.md`.
The per-file SHA-256 manifest of the change set is
`<outputs_root>/metrics/phase2_freeze_manifest_20261202.txt`.
