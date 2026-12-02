# FactRoute Phase 3A+ — Integrity Audit (Task A)

**Scope:** Post-hoc verification of Phase 3A repository state, preregistration, manifests, checkpoints, evaluation caches, instrument equivalence checks, exact patient/study counts, CheXbert denominators, and full CPU/tokenizer/GPU regression suites inside an isolated remote Git worktree on `10.20.49.124`.

**Overall Verdict:** **`REMOTE_VERIFIED`** — **No material implementation defect** invalidates any reported Phase 3A training, evaluation, or feature-extraction artifact. All Phase 3A caches and checkpoints are preserved untouched.

---

## 1. Repository State and Preregistration Integrity

| Item | Verified Value | Status |
|---|---|---|
| Remote authoritative repository | `<repo_root>` on remote execution host (`10.20.49.124`) | `REMOTE_VERIFIED` |
| Current `HEAD` (`main`) | `dbdb325b265117846aa1be9477ee2ec31c3ad7b2` (clean working tree) | `REMOTE_VERIFIED` |
| Reported revision `89d8435` | `89d8435f14fa60aaf6de446993b5a5e2f39d79df` (1 commit behind `HEAD`) | `REMOTE_VERIFIED` |
| Diff `89d8435..dbdb325` | Docs only: `phase3a_final_decision.md`, `phase3a_visual_learning_dynamics.md`, `phase3b_proposed_experiments.md` (+43/−4 lines); zero code changes | `REMOTE_VERIFIED` |
| Phase 2 freeze commit | `a3b0c27213f802d9274bdda677b7a21cd71d8f34` | `REMOTE_VERIFIED` |
| Phase 3A preregistration & B1 launch commit | `70ebb78afb01ef2f01577553c105bb67a5355b36` | `REMOTE_VERIFIED` |
| `origin/main` | `790965fce92e49015a91a60760c164c5846cad9a` (untouched; nothing pushed) | `REMOTE_VERIFIED` |
| Isolated Phase 3A+ worktree | `<outputs_root>/phase3a_plus/worktree` detached at `dbdb325` (with copied `configs/paths.yaml` and read-only symlink to `data/`) | `REMOTE_VERIFIED` |
| Preregistration body & addenda A1–A6 | `docs/phase3a_preregistration.md` body preserved unaltered; addenda A1–A6 verified timestamped and consistent with artifact logs | `LOCAL_REVIEWED`, `REMOTE_VERIFIED` |
| `experiments/RESULTS.md` | Untouched (confirmatory table remains unpopulated) | `REMOTE_VERIFIED` |

---

## 2. Manifests, Evaluation Sheet, and Exact Population Counts

All manifests and the evaluation sheet reside under `<outputs_root>/phase3a/` and match the SHA-256 digests recorded in `docs/phase3a_preregistration.md` §2. The test split was never read.

| Artifact | Split | Studies | Patients | Verified SHA-256 (prefix) | Status |
|---|---|---:|---:|---|---|
| `pilot_train_20k_seed2026.jsonl` | `train` | 20,000 | 8,094 | `7cc29c0065b9a1f7…43cda1` | `REMOTE_VERIFIED` |
| `val_monitor_500_seed2026.jsonl` | `val` | 500 | 201 | `07395c24eb37b302…00c113` | `REMOTE_VERIFIED` |
| `m3_train_1500_from_pilot_seed2026.jsonl` | `train` (⊂ pilot) | 1,500 | 583 | `28168bf221e6c53f…57d0d4` | `REMOTE_VERIFIED` |
| `mimic_cxr_val_sheet.json` | `val` | 1,131 label-bearing (5,170 rows, 12,376 Qs, 323 pairs) | 442 | `ba794c35d97c799c…5ee601` | `REMOTE_VERIFIED` |

### Exact Population Reconciliation

| Population | Total Studies / Patients | Label-Bearing (incl. Uncertain) | Definite-Bearing (`YES`/`NO`) | Definite Fact QA Cells | Status |
|---|---:|---:|---:|---:|---|
| Full validation (`val.jsonl`) | 1,151 / 448 | 1,131 / 442 | 1,106 / 433 | 2,198 (1,751 `YES`, 447 `NO`) | `REMOTE_VERIFIED` |
| Monitoring subset (`val_monitor_500`) | 500 / 201 | 492 / 199 | 478 / 194 | 946 (741 `YES`, 205 `NO`) | `REMOTE_VERIFIED` |

The 20 full-validation studies (8 monitoring studies) absent from `mimic_cxr_val_sheet.json` carry zero non-blank CheXpert cells and are consistently excluded across all five checkpoints.

---

## 3. Checkpoint Identifiers and Frozen-Path Integrity

Base backbone: MedGemma 1.5 4B IT (`Gemma3ForConditionalGeneration`), `config.json` SHA-1 `e7fd455ed9ac13bd`, LoRA Setting A (`r=16`, `α=32`, dropout `0.05`, language-model layers only: `29,802,496 / 4,329,881,968` trainable parameters = `0.688%`, `n_truncated = 0`, `skipped_batches = 0`, `1,250` optimizer steps over `20,000` studies in `11,641.9 s` = `3.24` GPU-h).

| Checkpoint Label | Artifact Path (`…/b1_report_sft/seed2026_pilot_train_20k_seed2026/`) | `adapter_sha1` | `adapter_model.safetensors` SHA-256 (prefix) | Size (bytes) | Status |
|---|---|---|---|---:|---|
| `step0000` (B0) | Pretrained base model (no adapter) | — | — | — | `REMOTE_VERIFIED` |
| `step0313` (25%) | `ckpt_step313` | `fa43d1cfb8ee1c42` | `6f47a9db66d5c31b` | 119,280,712 | `REMOTE_VERIFIED` |
| `step0625` (50%) | `ckpt_step625` | `f01f3883198065b2` | `d17ac3c86e646671` | 119,280,712 | `REMOTE_VERIFIED` |
| `step0938` (75%) | `ckpt_step938` | `46384e13635dde27` | `29cbbe06c3ab2f77` | 119,280,712 | `REMOTE_VERIFIED` |
| `step1250` (100%) | `ckpt_final` (= `ckpt_step1250`) | `b022b3d120d9dadd` | `09b5e9e46380760b` | 119,280,712 | `REMOTE_VERIFIED` |

### Frozen Vision Tower and Projector Verification (`m3_frozen_path_verification.json`, git `b20e30a`)

- Parameter digest over SigLIP vision tower + multimodal projector (`440` tensors, `419,820,400` parameters): SHA-256 `b713b486cbc2bfd8ab199be38bbc7083d213f62de3dc368314fbfa5d9d9e67d6`, identical across `step0000` (`phase3a_m3_step0000.npz`, SHA-256 `1e0527ae…`) and `step1250` (`phase3a_m3_step1250.npz`, SHA-256 `c220e97f…`).
- Extracted vision and projected features match with `max_abs_diff = 0.0` across all 1,500 M3 training studies and 500 validation monitoring studies (`trainable_feature_path = []`). Status: **`REMOTE_VERIFIED`**.

---

## 4. Instrument Equivalence, Cache Provenance, and CheXbert Denominators

### 4.1 B0 vs. Fresh B1 Step-0 Equivalence (`b0_b1_step0_consistency.json`)

- **First attempt (failed):** Executed at commit `0dd61be` on Card 2 (`11:42 UTC`, `0.02` GPU-h); crashed on a positional argument mismatch (`TaskCollator(max_length=...)`) in `scripts/phase3a_verify_b0_b1_consistency.py`. Preserved in Addendum A2.
- **Final verified run:** Fixed in commit `a76125a`, re-run on Card 1 (`13:26 UTC`, `0.08` GPU-h). Result: **`REMOTE_VERIFIED`** (`ENGINEERING_VERIFIED`):
  - Identical frozen-path SHA-256 (`b713b486…`), tokenizer (`GemmaTokenizer`, vocab `262,145`, `bos=2`, `eos=1`, `pad=0`, chat template SHA-256 `7de1c58e…`), image preprocessing (`896×896`, `RGB`, `mean=std=[0.5,0.5,0.5]`, `do_pan_and_scan=false`), prompt templates, and candidates `["YES", "NO", "UNCERTAIN"]`.
  - Fresh B0 vs. reloaded fresh step-0 LoRA adapter AND vs. cached `step0000`: **`max_abs_diff = 0.0`** across all **214** scored records (`n_answer_mismatches = 0`), **16** teacher-forced report losses, and **8/8** exact greedy generations.
  - Independently re-confirmed in Phase 3A+ Task D2 (`diag_d2_lora_scale_gpu.py`, `dbdb325`): scaling trained `ckpt_final` to `α = 0.0` reproduced freshly loaded B0 with `max_abs_diff_log_prob = 0.0`, `max_abs_diff_report_loss = 0.0`, and `12/12` exact generations; `α = 1.0` reproduced cached `step1250` with `max_abs_diff = 0.0`.

### 4.2 Evaluation Cache Provenance & Compatibility

- Audited all **28** cache entries under `<outputs_root>/cache/phase3a/` (`report_loss: 6`, `generate: 8`, `clinical: 8`, `score: 6`).
- Distinct preprocessing configs across all 28 entries: **1** (100% identical).
- Distinct library-version bundles across all 28 entries: **1** (`python 3.10.20`, `torch 2.11.0+cu126`, `transformers 5.8.0`, `peft 0.19.1`, `numpy 2.2.6`).
- CheXbert label-batch invariance (`chexbert_label_batch_invariance.json`, git `0dd61be`): **`all_statuses_identical = true`** across batch sizes `{8, 16, 32, 64, 128}` on all 1,131 generated and 1,131 reference B0 reports (`0` of `15,834 × 14` statuses differ).

### 4.3 Exact CheXbert Denominators (`n = 1,131` Label-Bearing Validation Studies)

Recomputed directly from cached CheXbert status arrays (`stanford/chexbert/chexbert.pth`, `bert-base-uncased`, positive status `== 1` vs. `{0, 2, 3}`):

| Observation (5-Main Set) | `ref_pos` | B0 `pred_pos` / `TP` / `FP` / `FN` | B0 F1 | B1 `pred_pos` / `TP` / `FP` / `FN` | B1 F1 |
|---|---:|---|---:|---|---:|
| `enlarged_cardiomediastinum` | 61 | 19 / 2 / 17 / 59 | 0.0500 | 4 / 0 / 4 / 61 | 0.0000 |
| `cardiomegaly` | 252 | 251 / 133 / 118 / 119 | 0.5288 | 166 / 96 / 70 / 156 | 0.4593 |
| `edema` | 111 | 173 / 66 / 107 / 45 | 0.4648 | 33 / 18 / 15 / 93 | 0.2500 |
| `consolidation` | 26 | 16 / 0 / 16 / 26 | 0.0000 | 0 / 0 / 0 / 26 | 0.0000 |
| `pleural_effusion` | 258 | 368 / 213 / 155 / 45 | 0.6805 | 173 / 116 / 57 / 142 | 0.5383 |
| **5-Main Aggregate** | **708** | **827 / 414 / 413 / 294** | **Macro 0.3448 / Micro 0.5394** | **376 / 230 / 146 / 478** | **Macro 0.2495 / Micro 0.4244** |
| **14-All Aggregate** | — | Micro P 0.5215 / R 0.5420 | **Macro 0.3160 / Micro 0.5315** | Micro P 0.4987 / R 0.3780 | **Macro 0.2428 / Micro 0.4301** |

Both 5-main aggregates match `eval/step0000/summary.json` and `eval/step1250/summary.json` identically (`matches_summary = True`). Notice that 14-all micro precision changed minimally (`0.5215 → 0.4987`) while micro recall fell steeply (`0.5420 → 0.3780`).

---

## 5. Regression Suites Re-Run on Isolated Remote Revision (`dbdb325`)

Executed in `<outputs_root>/phase3a_plus/worktree` inside conda env `rg` (`task-260`, exit code `0`):

| Suite | Command | GPU | Result | Wall Time | Status |
|---|---|---|---|---:|---|
| CPU unit & integration | `pytest -m "not gpu and not real_tokenizer"` | CPU | **250 passed, 1 skipped**, 0 failed | 129.82 s | `REMOTE_VERIFIED` |
| Real MedGemma tokenizer | `pytest -m real_tokenizer` | CPU | **1 passed**, 0 failed | 9.38 s | `REMOTE_VERIFIED` |
| GPU forward, LoRA, CheXbert invariance | `CUDA_VISIBLE_DEVICES=1 pytest -m gpu` | Card 1 (`0 MiB` initial) | **3 passed**, 0 failed | 58.86 s (`0.0164` GPU-h) | `REMOTE_VERIFIED` |

**Transparency note on the 1 CPU skip:** `tests/test_config_paths.py:68` uses `@pytest.mark.skipif(not os.path.isdir(os.path.join(REPO_ROOT, ".git")))`. In a Git worktree, `.git` is a pointer file rather than a directory, causing that single guard test to skip; `configs/paths.yaml` remains properly gitignored in `<repo_root>`.

---

## 6. Integrity Conclusion

All Phase 3A manifests, checkpoints, frozen vision/projector weights, evaluation caches, instrument consistency checks, denominators, and regression suites are **`REMOTE_VERIFIED`**. No Phase 3A artifact requires regeneration.
