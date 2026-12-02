# FactRoute Phase 3A+ — B1 Replication Plan & Independent Visual Evaluation Protocol (Tasks E & F)

**Status:**
- **Task E (2-seed B1 replication):** **`PENDING_APPROVAL`** / **`NOT_RUN`** — no additional B1 training has been launched.
- **Task F (VinDr-CXR evaluation-only integration):** **`BLOCKED`** / **`NOT_RUN`** — no dataset downloaded; awaits PhysioNet credential confirmation and explicit user authorization.
- **Human report-parser audit:** **`BLOCKED`** / **`NOT_RUN`** — explicitly unresolved; zero fabricated annotations.
- **Stage B candidate arms:** **`PENDING_APPROVAL`** / **`NOT_RUN`** — no Stage B training launched.

---

## 1. Task E — B1 Reproducibility Protocol (`PENDING_APPROVAL`, `NOT_RUN`)

### 1.1 Gate Verdict from Tasks A–D

Tasks A–D (`REMOTE_VERIFIED`) found **no material implementation defect** in the B1 training loop, `TaskCollator`, chat template, label mask, stop-token handling, frozen vision/projector path, evaluation sheet, or CheXbert scoring. The observed single-seed B1 degradation arises from learned generation behavior (upstream AP header-only `FINDINGS` targets + greedy decoding mode amplification + prefix lock-in) combined with out-of-format logit compression and between-observation language-prior shift.

Accordingly, the original Phase 3A pilot (`seed=2026`, commit `70ebb78`, `ckpt_final` SHA-256 `09b5e9e4…`) is **preserved untouched**, and we prepare two matched B1 replication runs to establish seed reproducibility before authorizing any Stage B method comparison.

### 1.2 Matched Two-Seed Replication Specification

Only training randomness (`--seed` / config `seed`, controlling LoRA initialization and epoch-1 `randperm` data order) changes between seeds `2026`, `1024`, and `42`. Everything else is held byte-for-byte identical:

| Parameter | Fixed Value (Identical Across Seeds `2026`, `1024`, `42`) |
|---|---|
| Training manifest | `<outputs_root>/phase3a/manifests/pilot_train_20k_seed2026.jsonl` (20,000 studies, 8,094 patients, SHA-256 `7cc29c00…43cda1`) |
| Backbone & adaptation | MedGemma 1.5 4B IT (`config.json` SHA-1 `e7fd455ed9ac13bd`), LoRA Setting A (`r=16`, `α=32`, dropout `0.05`, LM layers only; vision tower + projector frozen) |
| Objective & preprocessing | Standard B1 report SFT (`report_sft`), `sft_max_length=896`, `bf16`, `sdpa`, gradient checkpointing on |
| Optimizer & schedule | AdamW (`lr=1e-4`, `betas=(0.9, 0.999)`, `eps=1e-8`, `wd=0.01`), cosine schedule, 5% linear warmup (62 steps), `max_grad_norm=1.0` |
| Batch & budget | `per_device_batch_size=1`, `gradient_accumulation_steps=16` (eff. 16), exactly **1 epoch = 1,250 optimizer steps** |
| Checkpoints saved | `snapshot_steps: [313, 625, 938, 1250]` (saved for parity; **endpoint `ckpt_final` prioritized for evaluation**) |
| Evaluation sheet & protocol | `<outputs_root>/phase3a/sheets/mimic_cxr_val_sheet.json` (SHA-256 `ba794c35…5ee601`, 1,131 label-bearing val studies, 5,170 rows, 12,376 Qs, 323 pairs); greedy decoding `max_new_tokens=256`, `eos=[1,106]`, `batch_size=4`; CheXbert `batch_size=32`; `val` split only |
| Frozen visual feature reuse | Reuse verified `phase3a_m3_step0000.npz` vision/projector features (`b713b486…`); **skip redundant full layer-wise M3 extraction** for seeds `1024` and `42` (verify frozen-path parameter SHA-256 only, `< 5 s`) |

### 1.3 Prepared Configs & Exact Remote Commands (DO NOT RUN Until Approved)

Create two thin configs inheriting `configs/pilot/b1_pilot20k.yaml` changing only `seed: 1024` (`configs/pilot/b1_pilot20k_seed1024.yaml`) and `seed: 42` (`configs/pilot/b1_pilot20k_seed42.yaml`), then execute inside an isolated clean remote worktree on genuinely idle GPUs (`1` process/GPU, max `2` concurrent GPUs):

```bash
# Seed 1024 — Training (est. ~3.24 GPU-h) + Endpoint Evaluation (est. ~1.72 GPU-h)
CUDA_VISIBLE_DEVICES=<idle_gpu_a> python scripts/train.py \
  -c configs/pilot/b1_pilot20k_seed1024.yaml \
  --studies-file <outputs_root>/phase3a/manifests/pilot_train_20k_seed2026.jsonl

CUDA_VISIBLE_DEVICES=<idle_gpu_a> python scripts/phase3a_monitor.py \
  --sheet <outputs_root>/phase3a/sheets/mimic_cxr_val_sheet.json \
  --adapter <outputs_root>/mimic_cxr/b1_report_sft/seed1024_pilot_train_20k_seed2026/ckpt_final \
  --out-dir <outputs_root>/phase3a_plus/repl/seed1024_step1250 \
  --batch-score 12 --batch-generate 4 --batch-label 32

# Seed 42 — Training (est. ~3.24 GPU-h) + Endpoint Evaluation (est. ~1.72 GPU-h)
CUDA_VISIBLE_DEVICES=<idle_gpu_b> python scripts/train.py \
  -c configs/pilot/b1_pilot20k_seed42.yaml \
  --studies-file <outputs_root>/phase3a/manifests/pilot_train_20k_seed2026.jsonl

CUDA_VISIBLE_DEVICES=<idle_gpu_b> python scripts/phase3a_monitor.py \
  --sheet <outputs_root>/phase3a/sheets/mimic_cxr_val_sheet.json \
  --adapter <outputs_root>/mimic_cxr/b1_report_sft/seed42_pilot_train_20k_seed2026/ckpt_final \
  --out-dir <outputs_root>/phase3a_plus/repl/seed42_step1250 \
  --batch-score 12 --batch-generate 4 --batch-label 32
```

### 1.4 Budget Estimate (`PENDING_APPROVAL`)

| Component | Per Seed | 2 Additional Seeds (`1024`, `42`) | Basis |
|---|---:|---:|---|
| 1-epoch B1 training (`1,250` steps, `20,000` studies) | `3.24` GPU-h | **`~6.48` GPU-h** | Measured `seed=2026` wall time (`11,641.9 s`) |
| Endpoint evaluation (`step1250`, full `1,131` val: QA + loss + gen + CheXbert) | `1.72` GPU-h | **`~3.44` GPU-h** | Measured `step1250` endpoint eval |
| Frozen-path SHA-256 check + cross-seed CPU analysis | `< 0.01` GPU-h | `< 0.02` GPU-h | CPU / 5 s load |
| **Total Replication Budget** | **`~4.97` GPU-h** | **`~9.94` GPU-h** (`~6.5` train + `~3.4` eval) | **Requires explicit user approval** |

### 1.5 Statistical Analysis & Variance Decomposition Plan

Every endpoint metric (CheXbert 5-main & 14-all macro/micro F1, AP/PA stratified F1, AP header-only rate, top-3 stock share, Fact QA accuracy/balanced accuracy/AUROC/ECE/Brier, `no_image` accuracy & `YES` rate, `V_norm` & `V_raw` by polarity, `D_logodds`, `S_prob`, `pairwise_accuracy`, `nt_disturbance_logodds`) will report **two distinct uncertainty quantities** without conflating them:

1. **Evaluation-sample uncertainty (within each seed):** Patient-clustered 95% bootstrap CI (`2,000` draws) for study/fact metrics, and **dependence-aware dyadic estimators** (Cameron–Gelbach–Miller analytical dyadic SE + leave-one-patient-out jackknife + Owen pigeonhole two-way patient bootstrap) for all matched-pair metrics — replacing Phase 3A's degenerate giant-component bootstrap.
2. **Training-seed variability (across seeds `{2026, 1024, 42}`):** Individual seed point estimates, 3-seed mean, sample standard deviation (`ddof=1`), and min–max range, plus paired B1-minus-B0 contrasts averaged per seed. Particular diagnostic focus: verify whether AP header-only termination rate (`15.9%` on seed 2026) exhibits high seed variance due to opening-token argmax hypersensitivity (as predicted by the `step938 → 1250` cosine `0.9985` jump), while logit compression (`D_lo`), prior shift (`no_image` YES rate), and selective AUROC drops (`pneumothorax`) remain low-variance across seeds.

*(Note: A separate clean-target sensitivity variant excluding the 150 header-only MIMIC `FINDINGS` rows from training is a potential **secondary** diagnostic sensitivity arm for later consideration — it must NEVER replace or silently modify the canonical B1 baseline.)*

---

## 2. Task F — Evaluation-Only VinDr-CXR Integration Plan (`BLOCKED` / `NOT_RUN`)

**Status:** **`BLOCKED`** — dataset is **NOT_AVAILABLE** on `10.20.49.124` and **NOT_DOWNLOADED**. No download or data-protocol modification may occur without PhysioNet credential verification and explicit user authorization.

### 2.1 Access, Licensing, Provenance, and Preprocessing Requirements

| Dimension | Verified Facts (PhysioNet Record v1.0.0 & Nguyen et al., *Scientific Data* 2022) | Operational Requirement / Caveat |
|---|---|---|
| Access & License | Credentialed PhysioNet access + CITI "Data or Specimens Only Research" + PhysioNet Credentialed Health Data License 1.5.0 & DUA | User (credential holder) must authorize and obtain access; agent cannot sign DUA or download unapproved restricted data. Derived files stay strictly on remote host. |
| Scope & Footprint | **Test split only** (`3,000` DICOM images, `31.3 GB`; `2,052` normal / `948` abnormal) sufficient for evaluation-only protocol; `15,000`-image train split (`161 GB`) NOT used for training or HPO | Never use VinDr-CXR for training, early stopping, prompt tuning, or threshold/scale selection. |
| Radiologist Provenance | 17 experienced radiologists (`≥ 8` years) across two Hanoi hospitals (2018–2020, 7 scanner vendors). **Test set:** 3 independent readers + 2 senior consensus reviewers (5-radiologist consensus released). **Train set:** 3 independent readers (`rad_id` released, useful only for inter-reader noise reference). | Labels come directly from **image reading**, breaking MIMIC's report-derived circularity. Note: patient IDs are NOT documented in released metadata — must verify after access; uncertainty defaults to image-level intervals unless patient IDs exist. |
| Image Preprocessing | Raw DICOM (`~2,748 × 2,394 px` median) → deterministic 8-bit RGB PNG conversion honoring `PhotometricInterpretation` (`MONOCHROME1` inversion!), `VOILUT`/`WindowCenter`/`WindowWidth` (or documented min-max fallback), recorded SHA-256 per file, then MedGemma standard `896 × 896` preprocessing (`mean=std=[0.5,0.5,0.5]`, `do_pan_and_scan=false`) | Conversion script and per-file hashes must be frozen before any model forward. |
| Projection Compatibility | **100% PA** (AP, lateral, and pediatric films removed via CNN classifier; small residual misclassification possible) | MIMIC-CXR val is **53.5% AP / 46.5% PA**. Every VinDr-CXR result MUST be compared strictly against the **MIMIC-CXR PA-only validation subset** (`n=526`), NEVER pooled MIMIC AP+PA! |
| Possible Pretraining Overlap | MedGemma 1.5's exact pretraining corpus is not fully public (known to include MIMIC-CXR/CheXpert; VinDr-CXR inclusion status unknown) | State pretraining-overlap caveat alongside every B0/B1 VinDr-CXR result; focus primarily on the **paired B1 − B0 delta** under MIMIC report SFT. |

### 2.2 Ontology Mapping, Explicit-Negative Semantics, and Unmapped Categories

VinDr-CXR provides 22 local findings + 6 global diagnoses encoded `1 / 0`. **Missing or unmapped categories are NEVER treated as negative.**

| FactRoute Observation | VinDr-CXR Category | Mapping Tier | Primary Eval Eligibility | Caveats |
|---|---|---|---|---|
| `cardiomegaly` | `Cardiomegaly` (local) | **Direct** | **Primary** (high support, ~12.1% train) | High-priority B0 vs. B1 target |
| `pleural_effusion` | `Pleural effusion` (local) | **Direct** | **Primary** (~4.2% train) | High-priority B0 vs. B1 target |
| `lung_opacity` | `Lung opacity` (local) | **Direct** | **Primary** (~3.7% train) | Direct visual match |
| `pneumothorax` | `Pneumothorax` (local) | **Direct** | **Primary** (check test pos count `≥ 15`) | Crucial test of B1's `-0.088` MIMIC AUROC drop! |
| `consolidation` | `Consolidation` (local) | **Direct** | **Primary** (if test pos `≥ 15`) | Verify support after access |
| `atelectasis` | `Atelectasis` (local) | **Direct** | **Primary** (if test pos `≥ 15`) | Crucial test of B1's `no_image` prior flip! |
| `pneumonia` | `Pneumonia` (global) | **Direct (impression-level)** | **Primary (flagged)** (~3.1% train) | Global clinical diagnosis vs. local finding |
| `no_finding` | `No finding` (global) | **Direct** | **Primary** (~70.7% train; 2,052/3,000 test) | Strongest explicit-normality reference |
| `lung_lesion` | `Nodule/Mass` (local) | **Partial** | Secondary only | Excludes cavity, cyst, other lesion |
| `pleural_other` | `Pleural thickening` (local) | **Partial** | Secondary only | Narrower than CheXpert `pleural_other` |
| `fracture` | `Rib fracture` ∪ `Clavicle fracture` | **Partial** | Secondary only | Narrower than any-bone fracture |
| `enlarged_cardiomediastinum` | `Aortic enlargement` (+ `Mediastinal shift`) | **Partial / Concept-shifted** | Excluded from primary | Aortic knob ≠ general mediastinal widening |
| `edema` | `Edema` (local) | **Direct, support-starved** | Excluded (`NOT_MEASURABLE` if `< 10` pos) | Only 1 positive image in 15k train! |
| `support_devices` | *(none)* | **Unmappable** | **Excluded (`UNMAPPED`)** | Never score or impute as `0` |

**Unmapped VinDr-CXR categories (14):** `Calcification`, `Emphysema`, `Enlarged PA`, `ILD`, `Infiltration`, `Lung cavity`, `Lung cyst`, `Mediastinal shift`, `Pulmonary fibrosis`, `Other lesion`, `Lung tumor`, `Tuberculosis`, `Other diseases`, `COPD`. Studies positive for these remain abnormal (`No finding = 0`) and are never imputed as negatives for unrelated FactRoute categories.

**Explicit-Negative Semantics Gate (`NOT_VERIFIED` until human check):**
In VinDr-CXR, `0` denotes "not marked present by the 5-radiologist consensus," NOT an explicit written negated mention. Before treating `0` as an explicit negative for specificity / negative-stratum accuracy:
1. Treat `No finding == 1` images as the highest-confidence negative pool for specific pathologies, and report metrics **separately** under (a) all `0`-labeled consensus studies and (b) `No finding == 1` strictly normal consensus studies.
2. Conduct a bounded human verification on 100 stratified `0`-labeled consensus images (qualified reader/user) to estimate how often consensus `0` corresponds to explicit visual absence; until completed, label VinDr negative-stratum references `CONSENSUS_ABSENT_NOT_EXPLICIT_NEGATED`.

### 2.3 Fixed Evaluation-Only B0 vs. B1 Protocol (Post-Access, `NOT_RUN`)

- **Interface:** Standardized Fact QA candidate scoring (`MedGemmaBackbone.score_questions`, `YES`/`NO`/`UNCERTAIN`) on the 3,000 PA test images for the primary direct-mapped observations (`~8–9` questions × `3,000` images ≈ `~2.0` GPU-h per checkpoint; no report-text CheXbert since VinDr-CXR has no reports).
- **Controls:** `correct_image`, `no_image`, `neutral_image`, and `random_image` (same-split VinDr swap).
- **Metrics per reliably mapped observation & macro aggregate:** Visual discrimination (`AUROC`, `AUPRC` on `YES`-vs.-`NO` log-odds), calibration (`ECE`, `Brier`, mean confidence), false-positive rate on `No finding == 1` normals, positive omission rate (`1 − recall`) on consensus `1` cases, `V_norm` / `V_raw` / `acc_advantage`, and direct side-by-side comparison against **MIMIC-CXR PA-only** validation (`n=526`) to expose any divergence between report-derived agreement and radiologist image truth.

---

## 3. Unresolved Human Report-Parser Audit (`BLOCKED` / `NOT_RUN`)

- The Phase 2 100-mention precision audit sample (`50` negated / `40` present / `10` uncertain) and the Phase 3A proposed 100-report recall audit protocol (`40` present / `30` negated / `20` hedged / `10` normal, blind to parser output) remain **explicitly unresolved (`BLOCKED` / `NOT_RUN`)**.
- **Zero human annotations have been fabricated.** All rule-parser outputs (including expression-failure typing) remain strictly labeled **unaudited descriptive instruments**.

---

## 4. Stage B Fair-Comparison Readiness (`PENDING_APPROVAL`, `NOT_RUN`)

Consistent with `docs/phase3b_proposed_experiments.md` and the Phase 3A+ diagnostic findings:
- **M4 (selective state × supervision repair) is deferred** due to insufficient per-state candidate support (`31–42` candidates vs. `≥ 185` required per arm and state); Stage B adopts an **overall supervision-effect analysis** without selective-repair claims.
- **Comparison arm family (for future authorization after B1 replication):**
  1. **Validated B1** (3 seeds: `2026`, `1024`, `42`; unmodified canonical baseline — NEVER artificially weakened).
  2. **Compute-matched B1-Extended** (single-pass patient-disjoint superset at matched optimizer steps/GPU-h).
  3. **B2** (report SFT + balanced generative Fact QA).
  4. **CF-Matched-QA** (matched-pair Fact QA without hinge ranking — isolates ranking loss from extra image/label exposure).
  5. **CF-Random**, **CF-Matched**, and **CF-Shuffle** (label-preserving pairing control).
  6. **B5** remains deferred and retains its original definition (Report + Fact + Alignment + Verification — no counterfactual ranking).
- **Primary Stage B visual endpoints (informed by Task C/D):** Lead with scale-invariant **within-observation AUROC**, **matched-pair pairwise rank accuracy**, **accuracy-based image advantage** (vs. `no_image`, `neutral_image`, `random_image`), **explicit-negative recall/specificity**, **matched-pair signal-to-disturbance ratio (`D_lo / nt_lo`)**, **conflict-prefix robustness**, and **PA-stratified + full CheXbert F1**, keeping raw/normalized `V_t` and `D_logodds` as secondary likelihood/calibration diagnostics alongside dependence-aware dyadic CIs.
