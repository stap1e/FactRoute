# FactRoute Phase 3B — Complete Experiment Matrix, Evaluation Protocol & Statistical Analysis Plan

**Status:** `PLAN_AWAITING_BUDGET_APPROVAL` (zero full Phase 3B training executed; bounded GPU smoke tests ≤ `2.0` GPU-h only prior to Step I approval)  
**Primary Training Population:** Frozen `B1-Clean` manifest (`pilot_train_20k_b1_clean_seed2026.jsonl`, SHA-256 `7db744ff…`, `19,842` studies, `8,080` patients, `0` missing images)  
**Primary Validation Population:** Frozen `mimic_cxr_val_sheet.json` (canonical SHA-256 `ba794c35…`, `1,131` label-bearing / `1,151` total studies, `448` patients) + strictly patient-disjoint 2×2 panel `task_d2_indep_2x2_panel.json` (`7882b569…`, `52` pairs, `94` panel patients)  
**Held-Out Test Set:** `test.jsonl` (`2,210` studies, `285` patients) — **STRICTLY UNTOUCHED** during Phase 3B development and model selection.

---

## 1. Existing Baselines Reused (0 Additional Training Cost)

| Run ID | Seed | Manifest | Setting | Steps | Status |
|---|---:|---|---|---:|---|
| `B0` *(pretrained MedGemma 1.5-4B-IT)* | — | — | Frozen | `0` | Existing (`10.20.49.122`) |
| `B1-Clean` *(Phase 3A++ baseline)* | `2026` | `B1-Clean` (`7db744ff…`) | Setting A | `1,240` | Existing (`ckpt_final` `85884a14…`) |
| `B1-RandomDrop` *(H7 matched control)* | `2026` | `B1-RandomDrop` (`35310080…`) | Setting A | `1,240` | Existing (`ckpt_final` `0ced39d8…`) |

---

## 2. Four-Stage Phase 3B Experiment Matrix

### Stage A — Baseline Reproducibility & H7 Multi-Seed Confirmation

| Exp ID | Config (`configs/phase3b/`) | Seed | Manifest | Setting | Objective | Steps | Causal Purpose |
|---|---|---:|---|---|---|---:|---|
| `A1` | `b1_clean_seed1024.yaml` | `1024` | `B1-Clean` | A | `L_report` | `1,240` | Seed-2 replication of `B1-Clean` |
| `A2` | `b1_clean_seed42.yaml` | `42` | `B1-Clean` | A | `L_report` | `1,240` | Seed-3 replication of `B1-Clean` (3-seed mean ± SD) |
| `A3` *(optional H7)* | `b1_randomdrop_seed1024.yaml` | `1024` | `B1-RandomDrop` | A | `L_report` | `1,240` | Matched control seed-2 for H7 confirmatory check |
| `A4` *(optional H7)* | `b1_randomdrop_seed42.yaml` | `42` | `B1-RandomDrop` | A | `L_report` | `1,240` | Matched control seed-3 for H7 confirmatory check |

*(Priority tier: `A1` and `A2` are Core; `A3` and `A4` are included in the confirmatory H7 option and budgeted transparently so the user can approve Core vs. Core+H7.)*

### Stage B — Fact Supervision vs. Context-Conditioned Fact Supervision (Matched Compute, Setting A, Screening Seed `2026`)

All Stage B arms use the exact same `B1-Clean` `19,842` studies, Setting A (`29.8M` LM LoRA params), `bs=1 × accum=16`, AdamW `lr=1e-4`, cosine warmup `5%`, `seed=2026`:

| Exp ID | Config (`configs/phase3b/`) | Instances | Steps | Objective | Isolated Causal Contrast |
|---|---|---:|---:|---|---|
| *(Ref)* | `B1-Clean` (`seed=2026`, existing) | `19,842` reports | `1,240` | `L_report` | Equal-report-exposure reference |
| `B1-Ext` | `b1_extended.yaml` | `37,840` reports *(2-pass capped)* | **`2,382`** | `L_report` | Compute & step control vs. `B2` / `B2-Ctx` *(snapshot at `1,240`)* |
| `B2` | `b2_fact_qa.yaml` | `19,842` reports + `18,275` Fact QA | **`2,382`** | `L_report + 1.0 L_fact` | Isolates ordinary Fact QA vs. `B1-Ext` (H-C baseline) |
| `B2-Ctx` | `b2_ctx_fact_qa.yaml` | `19,842` reports + `18,275` Context Fact QA *(exact same QA pairs)* | **`2,382`** | `L_report + 1.0 L_ctx` | **Primary H-C contrast:** `B2-Ctx` vs. `B2` (identical studies, obs, targets, steps; differs ONLY in balanced textual context) |

*(Exact `n_qa` is verified dynamically from `B1-Clean` deterministic sampling; `B1-Extended` `max_steps` is set to match `B2` and `B2-Ctx` to the exact single optimizer step!)*

### Stage C — Visual Representation Learning (Visual-Only, Screening Seed `2026`)

All Stage C arms train exclusively on `B1-Clean` (`19,842` images) with audited masked binary BCE (`L_visual`, 13 active pathology observations, `no_finding` masked) and ZERO text input (`lambda_report = lambda_fact = lambda_ctx = 0`):

| Exp ID | Config (`configs/phase3b/`) | Vision Encoder | Visual Head | Adaptation Mode | Scientific Question Answered |
|---|---|---|---|---|---|
| `C1` | `visual_probe_linear.yaml` | Frozen MedSigLIP | A1 Global Linear | `FROZEN_VISUAL_PROBE` | Linear decodability of frozen `E_v(I)` |
| `C2` | `visual_probe_mlp.yaml` | Frozen MedSigLIP | A2 Global MLP | `FROZEN_VISUAL_PROBE` | Nonlinear decodability of frozen `E_v(I)` |
| `C3` | `visual_probe_concept_query.yaml` | Frozen MedSigLIP | A3 Concept Query | `FROZEN_VISUAL_PROBE` | Does spatial Concept Query beat global pooling (Q3)? |
| `C4` | `visual_lora_concept_query.yaml` | **Visual LoRA** (`layers.19..26` attn, `r=16`) | A3 Concept Query | `Setting C-VisOnly` | Does Visual LoRA beat frozen encoder (Q1, Q2)? |

**Stage C Execution Gate:** `C1–C3` execute on cached/frozen `Z_v` features first; `C4` runs only after `C1–C3` and GPU gradient-flow smoke tests pass.

### Stage D — Combined Method: Controlled 2×2 Factorial (`Visual × Context`, Identical Setting C, Screening Seed `2026`)

To avoid confounding auxiliary losses with parameter-update capacity, **all four Stage D arms use identical Setting C** (`Visual LoRA layers.19..26 attn + trainable Projector + LM LoRA`), identical `B1-Clean` studies, and matched `2,382` optimizer steps (`Baseline` and `Visual` run 2-pass report SFT capped at `max_steps = 2,382` so all 4 arms share exact step budget; `Visual` head = winning Stage C architecture, default A3 Concept Query):

| Exp ID | Config (`configs/phase3b/`) | Setting | `lambda_visual` | `lambda_ctx` | Steps | Factorial Cell |
|---|---|---|---:|---:|---:|---|
| `D0` | `factorial_baseline.yaml` | **C** | `0.0` (OFF) | `0.0` (OFF) | `2,382` | `(Visual=OFF, Context=OFF)` — Setting C baseline |
| `D1` | `factorial_visual.yaml` | **C** | `0.5` (ON) | `0.0` (OFF) | `2,382` | `(Visual=ON, Context=OFF)` — isolates `L_visual` main effect |
| `D2` | `factorial_context.yaml` | **C** | `0.0` (OFF) | `1.0` (ON) | `2,382` | `(Visual=OFF, Context=ON)` — isolates `L_ctx` main effect |
| `D3` | `factorial_full.yaml` | **C** | `0.5` (ON) | `1.0` (ON) | `2,382` | `(Visual=ON, Context=ON)` — tests H-VC complementarity & interaction |

**Multi-Seed Confirmatory Promotion Rule:** Stage B, C, and D run initially on screening seed `2026`. Only the winning contrast(s) showing clear validation gains advance to confirmatory 3-seed replication (`seeds 1024, 42`, requiring separate or explicitly budgeted compute) before making any confirmatory scientific claim.

---

## 3. Fixed Three-Capability Evaluation Protocol (`scripts/phase3b/eval_phase3b.py`)

Every trained model (and frozen probe where applicable) is evaluated on the exact same validation manifests (`test.jsonl` untouched):

### 3.1 Capability 1 — Visual Understanding (Visual Head + LM Correct-Image Log-Odds)
- Per-class **AUROC**, **AUPRC**, **balanced accuracy**, **sensitivity**, **specificity**, **Brier score**, and **ECE (10-bin calibration)** across all evaluable observations (12 binary-evaluable observations + 10 core well-supported observations matching Phase 3A++; `pleural_other` and `no_finding` explicitly reported as `undefined` with exact denominators, never imputed as 0).
- Macro and micro averages over evaluable observations, plus exact `(n_pos, n_neg, n_patients)` denominators.

### 3.2 Capability 2 — Visual Evidence Utilization
- Full frozen `mimic_cxr_val_sheet.json` (`1,131` studies, `448` patients):
  - `correct_image`, `no_image`, `neutral_image`, `random_image`, `matched_opposite_image`.
  - Accuracy-based image advantage (`Acc(correct) − Acc(control)`), direct Fact QA accuracy & balanced accuracy, matched-pair pairwise visual ranking accuracy (`323` pairs), target-specific response sensitivity `S_prob` & `D_logodds`, and non-target disturbance `|Δp|`.
- Strictly patient-disjoint 2×2 `Image × Context` intervention (`task_d2_indep_2x2_panel.json`, `52` pairs / `74` pair patients + `30` natural self-erroneous openings):
  - 2×2 cell means (`I+_C0`, `I-_C0`, `I+_C+`, `I-_C-`, `I+_C-`, `I-_C+`), main effect of Image, main effect of Text, `|Δ_img| / |Δ_txt|` ratio, `Img × Txt` interaction, **Conflict Follows-Image Rate** vs. **Conflict Follows-Text Rate**, pairwise visual ranking given `C0 / Ctx+ / Ctx-`, and natural self-erroneous prefix QA accuracy & continuation recovery.

### 3.3 Capability 3 — Free-Form Report Generation
- Full validation greedy generation (`max_new_tokens = 256`, `do_sample = False`, `num_beams = 1`, `eos = [1, 106]`, `batch_size = 4`):
  - **CheXbert 5-main** and **14-all** Macro/Micro F1, Precision, Recall (overall, AP `n=605`, PA `n=526`).
  - Report length (`mean / median / p05 / ≤10w%`), **top-3 exact template concentration**, unique exact count, **AP & overall header-only generation rate**.
  - Fact omission and unsupported assertion rates (clearly tagged as rule-parser reference agreement, unaudited instrument — never primary confirmatory visual truth).
  - Teacher-forced validation report loss.
  - *(RadGraph / GREEN are NOT installed/approved and are marked `NOT_INTEGRATED`, never approximated.)*

---

## 4. Patient-Aware Statistical Analysis Plan

Individual studies from the same patient are **never** treated as statistically independent:

1. **Single-study metrics (AUROC, AUPRC, Brier, CheXbert F1, HO rate, Fact QA acc):** Paired **patient-clustered bootstrap** (`B = 2,000` resamples with replacement over unique `patient_id` clusters, fixed seed `2026`) yielding point estimates, paired differences `Δ`, and percentile `95%` confidence intervals, always accompanied by `(n_studies, n_patients, n_pos, n_neg)`.
2. **Matched-pair / 2×2 metrics (pairs sharing patients across studies):** **Three dependence-aware intervals** matching Phase 3A++ (`docs/phase3a_pp_gpu_diagnostics.md`): analytical dyadic cluster-robust SE (Aronow–Samii–Assenova), leave-one-patient-out jackknife, and pigeonhole two-way patient bootstrap (`B = 2,000`).
3. **Multiplicity & seed reporting:** Report per-class results and seed-level variability (`mean ± SD` across seeds for replicated arms); apply Holm–Bonferroni correction across pre-specified primary family contrasts (`B2-Ctx vs. B2`, `B2-Ctx vs. B1-Ext`, `D1 vs. D0`, `D2 vs. D0`, `D3 vs. D1`, `D3 vs. D2`).
4. **Evidence taxonomy:** Every finding is strictly tagged as `ENGINEERING_VERIFIED`, `PILOT_OBSERVED` (single seed), `CONFIRMATORY` (≥ 3 seeds + preregistered contrast), `NOT_TESTED`, or `BLOCKED`.
