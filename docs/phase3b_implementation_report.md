# FactRoute Phase 3B — Implementation Report & Verification Summary

**Authoritative Execution Host:** `10.20.49.122` (`nudt`, 8× NVIDIA GeForce RTX 4090 24 GB)  
**Runtime Stack:** `python 3.10.20`, `torch 2.6.0+cu124`, `transformers 5.8.0`, `peft 0.19.1`, `accelerate 1.13.0`, `pytest 9.1.1`  
**Status:** **`ENGINEERING_VERIFIED`** (all 12 Section 11 testing categories passed, including real MedGemma 1.5-4B-IT GPU integration, end-to-end training/resume smoke tests, and full 6-component validation evaluation; **no full Phase 3B training executed prior to budget approval**).

---

## 1. Implemented Modules & Architecture Modifications

All Phase 3B code integrates directly into the existing FactRoute package layering (`data -> models -> losses -> training -> evaluation -> analysis`) without introducing a disconnected framework or breaking any existing baseline behavior.

### 1.1 Core Package Additions & Extensions (`factroute/`)

| Module | Role | Key Contracts & Invariants |
|---|---|---|
| `factroute/losses/visual_loss.py` *(new)* | Algorithm A masked multi-label BCE | Implements `L_visual = sum(m_k * BCEWithLogits(l_k, y_k; w_k)) / max(sum(m_k), 1)` in `float32`; respects `active_class_mask` (auto-disabling single-class `no_finding`); returns finite graph-connected `0.0` on empty mask (never `NaN`); rejects non-binary targets. |
| `factroute/models/visual_head.py` *(new)* | Algorithm A visual feature readers (A1 / A2 / A3) | Mutually exclusive controlled heads: `GlobalLinearVisualHead` (A1), `GlobalMLPVisualHead` (A2), and `MedicalConceptQueryHead` (A3: `K = 14` learnable queries, multi-head cross-attention over `4096 × 1152` visual patch tokens, per-concept independent linear classifiers `(W_k, b_k)`). Strictly image-only; never accepts report or answer tokens. |
| `factroute/data/context_fact_qa.py` *(new)* | Algorithm B matched `B2` / `B2-Ctx` builders, visual target extractor, leakage auditor | `build_matched_qa_streams` draws ONE deterministic `sample_balanced` Fact QA pool (`18,275` instances on `B1-Clean`) and emits 1-to-1 matched ordinary `B2` (`fact_prediction`) and `B2-Ctx` (`context_fact_qa`) with balanced `neutral / consistent / conflicting / self_erroneous_draft` contexts. Per-target running cursors enforce exact polarity/type symmetry (`MI = 0.0000` nats on `B1-Clean`). `audit_context_leakage` enforces zero answer-token leaks, zero overlap with frozen validation 2×2 templates (`FORBIDDEN_EVAL_STRINGS`), and zero held-out patient overlap. `compute_train_visual_class_stats` strictly requires `split == "train"` and auto-masks single-class `no_finding`. |
| `factroute/data/collator.py` *(extended)* | Context + visual collators | Backward-compatibly prepends `inst["context"]` before `<start_of_image>` in `TaskCollator._messages` (matching `MedGemmaBackbone._user_content` byte-for-byte), carries `visual_labels` / `visual_mask` / `images_per_study` on report batches, and adds `VisualCollator` + `Phase3BCollator` for image-only Stage C batches. |
| `factroute/models/lora.py` *(extended)* | Algorithm C verified adaptation settings (A / B / C / C-VisOnly) | Adds verified `transformers 5.8.0` SigLIP target presets (`VISION_TOP8_ATTN_LORA_REGEX` covering `layers.19..26.self_attn.{q,k,v,out}_proj`, `VISION_ALL_ATTN_LORA_REGEX`), Setting C `include_lm_lora` and `train_projector` flags, `parameter_inventory()`, and `assert_adaptation_setting()` (refusing silent setting substitution). |
| `factroute/models/medgemma.py` *(extended)* | Single-pass visual hooks & per-submodule `no_grad` | Splits frozen `no_grad` wrapping so Setting B runs frozen `vision_tower` under `no_grad` while keeping `multi_modal_projector` trainable; adds `vision_features()`, `vision_feature_dim()`, `visual_path_trainable()`, `parameter_inventory()`, and `forward_report_with_visual()` (single-pass forward hook capturing live `Z_v` or `Z_p` without duplicating SigLIP computation). |
| `factroute/training/phase3b_trainer.py` *(new)* | Unified multi-objective trainer | Implements `L = lambda_report L_report + lambda_fact L_fact + lambda_ctx L_context_fact + lambda_visual L_visual` with independent switches, differential-LR optimizer groups (`language_model`, `vision_tower`, `projector`, `visual_head`), strict gradient-flow guard (refuses `L_visual > 0` without trainable upstream vision/projector unless `allow_frozen_visual_probe=True`), exact `max_steps` cap, atomic checkpoint save & bit-identical resume (PEFT + `visual_head` and frozen-probe `visual_head`-only), periodic snapshots, per-objective CSV/JSONL logging, per-module gradient norms, peak VRAM, and processed + supervised token accounting. |
| `factroute/evaluation/phase3b_metrics.py` *(new)* | Three-capability & patient-aware statistics | Per-class AUROC, AUPRC, balanced accuracy, sensitivity, specificity, Brier, ECE (10-bin), macro/micro (`all-evaluable` + `core-10`), `is_header_only_report`, `report_generation_quality`, `patient_clustered_bootstrap`, `dependence_aware_pair_ci` (dyadic SE, LOPO jackknife, pigeonhole two-way patient bootstrap), `holm_bonferroni`, `summarize_2x2_panel_scores`, and `seed_summary`. |

### 1.2 Configurations, Scripts & Orchestration

- **17 path-free YAML configs (`configs/phase3b/`):** `_base_phase3b.yaml`, Stage A (`b1_clean_seed{1024,42}`, `b1_randomdrop_seed{1024,42}`), Stage B (`b1_extended`, `b2_fact_qa`, `b2_ctx_fact_qa`), Stage C (`visual_probe_{linear,mlp,concept_query}`, `visual_lora_concept_query`), Setting B control (`setting_b_projector_control`), and Stage D 2×2 factorial (`factorial_{baseline,visual,context,full}`). Verified zero host paths via automated test.
- **Entry points & orchestrator (`scripts/phase3b/`):** `train_phase3b.py`, `eval_phase3b.py`, `compare_phase3b.py`, and `run_phase3b.sh` (`set -euo pipefail`, pre-run GPU memory + compute-app idle check, `flock` duplicate-launch prevention, skip-completed & auto-resume from `ckpt_latest`, per-run logs, persistent JSONL run ledger).

---

## 2. Verification & Test Suite Results (`10.20.49.122`)

### 2.1 Automated Pytest Coverage (All 12 Section 11 Categories)

| Suite | Command (`rg` env on `10.20.49.122`) | Result | Categories Verified |
|---|---|---|---:|
| **Full CPU Suite** *(existing + Phase 3B)* | `pytest -q -m "not gpu and not real_tokenizer"` | **`270 passed, 0 failed`** (`233.3 s`) | Cat. 1, 3, 4, 5, 6, 7, 8, 9, 10, 11 (zero regressions on all 251 existing tests + 19 new Phase 3B tests) |
| **Real Tokenizer Suite** | `pytest -v -m "real_tokenizer"` | **`2 passed, 0 failed`** (`13.2 s`) | Cat. 2 (real MedGemma 1.5-4B-IT processor: `<bos>`, `add_special_tokens=False`, 256 image `token_type_ids`, exact `context_fact_qa` prompt masking, `<end_of_turn>` preserved) |
| **GPU Integration Suite** | `CUDA_VISIBLE_DEVICES=2 pytest -v -m gpu` | **`5 passed, 0 failed`** (`597.4 s` / `0.1659 GPU-h`) | Cat. 12 (existing 3 GPU tests + real MedGemma 1.5-4B-IT Setting B & Setting C exact param counts, A1/A2/A3 visual heads on `4096 × 1152` `Z_v`, single-pass visual hook gradient propagation to `vision_tower` LoRA, `projector`, `language_model`, `visual_head`, and Context Fact QA backward) |

### 2.2 Bugs Caught & Fixed During Testing (With Regression Tests)

1. **`UNCERTAIN` context polarity skew (`context_fact_qa.py`):** Initial parity check flipped `"negative"` inside `conflicting` while `unc_flip` already incremented on `consistent`, causing `UNCERTAIN` instances to receive `positive` twice in a row. Fixed to consistent alternation; verified balanced polarity (`6,854` negative / `6,838` positive / `4,583` neutral across `18,275` `B1-Clean` QA instances, `MI = 0.0`) with regression assertion in `test_matched_b2_and_b2_ctx_balance_zero_leakage_and_uncertain_parity`.
2. **Small-bucket context type bias (`context_fact_qa.py`):** Caught during real-model Smoke 1 (`--limit 64`): resetting `rank % 4` at `0` inside every small `(condition, target)` bucket over-assigned `neutral` and `consistent` on rare observations / small subsets (`MI = 0.0276 > 0.02`, rejected loudly by `audit_context_leakage`). Fixed via per-target running cursors (`target_cursor`, `draft_cursor`) preserving exact `±1` balance at any sample size; added `test_small_bucket_context_balance_regression`.
3. **Resume throughput accounting (`scripts/phase3b/train_phase3b.py`):** Smoke 4B revealed `sec_per_step` divided resumed process wall time by cumulative `global_step` rather than `steps_this_run`. Fixed to track `optimizer_steps_this_run` cleanly.

### 2.3 Bounded Real-Model GPU Smoke & Resume Verification (GPU 2, `0.4272 GPU-h` + `0.1659 GPU-h` pytest = `0.5931 GPU-h` total ≤ `2.0 GPU-h`)

All 5 end-to-end smokes ran on real MIMIC-CXR images from `B1-Clean` and `val` (`ENGINEERING_VERIFIED` only — NOT scientific evidence):

| Smoke Run | Config | Trainable / Total Params | Steps | Steady `s/step` | Peak VRAM | Non-Finite Grads | Verified Behaviors |
|---|---|---:|---:|---:|---:|---:|---|
| `smoke_b2_ctx` | `b2_ctx_fact_qa.yaml` (Setting A) | `29,802,496 / 4.330B` (`0.688%`) | `4` | `10.01 s` | `10,059 MiB` | `0` | Context audit passed; `by_mod = {language_model: 1.0}` (vision/projector frozen); `loss_context_fact` finite |
| `smoke_visual_probe_cq` | `visual_probe_concept_query.yaml` (Frozen) | `864,014 / 4.301B` (`0.020%`) | `4` | `1.54 s` | `8,694 MiB` | `0` | Image-only `visual_only` batches (`sup_tok=0`); `by_mod = {visual_head: 1.0}` (vision frozen) |
| `smoke_visual_lora_cq` | `visual_lora_concept_query.yaml` (C-VisOnly) | `2,043,662 / 4.302B` (`0.048%`) | `4` | `1.50 s` | `14,310 MiB` | `0` | `by_mod = {vision_tower: 0.0008, visual_head: 1.0}` (LM/projector frozen) |
| `smoke_factorial_full` (0→2, resume 2→4) | `factorial_full.yaml` (Setting C Joint) | `34,796,430 / 4.335B` (`0.803%`) | `2 + 2 = 4` | `12.14 s` | `10,421 MiB` | `0` | Exact checkpoint save + resume from step `2` (`epoch 0, batch 32`); `by_mod` non-zero across ALL 4 groups (`language_model`, `projector`, `vision_tower`, `visual_head`) |
| `smoke_eval_factorial_full` (`limit=8`) | `eval_phase3b.py` (all 6 components) | Loaded `ckpt_final` + `heads.pt` | `8` val studies | — | `9,645 MiB` | — | All 6 components (`visual`, `score`, `2x2`, `report_loss`, `generate`, `clinical` CheXbert) completed with `exit 0` (`294.6 s = 0.0818 GPU-h`) |

---

## 3. Known Limitations

1. **Report-derived labels on MIMIC-CXR:** Official CheXpert / CheXbert labels remain report-derived weak supervision, not independent radiologist image truth. VinDr-CXR remains unavailable / evaluation-only (not downloaded without authorization).
2. **`no_finding` lacks explicit negatives:** Automatically masked from binary visual BCE (`13` active pathology classes) and excluded from Phase 3B `B2` / `B2-Ctx` Fact QA to prevent single-class distortion.
3. **125,471 non-pilot MIMIC training images absent on `10.20.49.122`:** `B1-Extended` operates as a matched-step (`2,382`-step) 2-pass report-only control on the identical `19,842` `B1-Clean` studies rather than fresh non-pilot studies.
4. **Single idle GPU (`GPU 2`) currently available on `10.20.49.122`:** All full experiments are scheduled sequentially (`1` experiment per GPU) via `scripts/phase3b/run_phase3b.sh`.
5. **RadGraph / GREEN not integrated:** Report-generation evaluation relies on verified CheXbert (`5-main` and `14-all`), report length/diversity/header-only metrics, and rule-parser rates (tagged unaudited).
