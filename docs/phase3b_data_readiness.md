# FactRoute Phase 3B — Independent Dataset, Model, Cache & GPU Readiness Audit

**Audit Timestamp:** 2026-12-07 02:26 CST  
**Authoritative Execution Host:** `10.20.49.122` (`nudt`, 8× NVIDIA GeForce RTX 4090 24 GB)  
**Verified Repository State:** branch `main`, HEAD `bbf475720ae74ab8d6d3af00e965129fab2286d4`, `0` dirty files  
**Status:** **`ENGINEERING_VERIFIED`** for Phase 3B pilot-scale training (`B1-Clean` `19,842` studies, `val` `1,151` studies, `test` `2,210` studies untouched); two explicit scope constraints recorded in §7.

> [!NOTE]
> All checks below were independently re-executed on `10.20.49.122` on 2026-12-07 before any Phase 3B code modification. No prior readiness report was assumed valid without re-verification. Machine-specific absolute paths remain exclusively inside the gitignored `configs/paths.yaml` and are denoted by their path keys (`<processed_root>`, `<outputs_root>`, `<medgemma_dir>`, `<mimic_official_dir>`, `<ckpt_zoo_dir>`, `<iu_root>`).

---

## 1. Software Stack, Disk & GPU Ownership Audit

### 1.1 Runtime & Library Versions (`rg` environment)

| Component | Verified Version |
|---|---|
| Python | `3.10.20` |
| PyTorch / CUDA runtime | `2.6.0+cu124` (CUDA `12.4`) |
| Transformers | `5.8.0` |
| PEFT | `0.19.1` |
| Accelerate | `1.13.0` |
| Safetensors | `0.7.0` |
| NumPy / SciPy / scikit-learn | `2.2.6` / `1.15.3` / `1.7.2` |
| pytest | `9.1.1` |

### 1.2 Filesystem Capacity

| Mount | Size | Used | Available | Use% | Operational Rule |
|---|---:|---:|---:|---:|---|
| `/` | `438 G` | `411 G` | **`4.4 G`** | **`99%`** | **Never write caches, temp files, or artifacts to `/`, `/tmp`, or home caches.** |
| `/data` | `22 T` | `15 T` | **`6.6 T`** | `69%` | All outputs, checkpoints, feature caches, `TMPDIR`, and `HF_HOME` reside on `/data`. |

### 1.3 Live GPU Status & Process Ownership (2026-12-07 02:26 CST)

| GPU | Model | Used / Total MiB | Util% | Active Compute Processes (Owner) | Phase 3B Eligibility |
|---:|---|---:|---:|---|---|
| `0` | RTX 4090 | `12,469 / 24,564` | `63%` | 2× external (`yinlong`) | **DO NOT USE** |
| `1` | RTX 4090 | `17,261 / 24,564` | `81%` | 2× external (`pengyu`) | **DO NOT USE** |
| **`2`** | **RTX 4090** | **`1 / 24,564`** | **`0%`** | **None (`0` processes)** | **CONFIRMED IDLE (eligible)** |
| `3` | RTX 4090 | `19,181 / 24,564` | `0%` | 1× external (`yinlong`) — low util ≠ free | **DO NOT USE** |
| `4` | RTX 4090 | `6,493 / 24,564` | `52%` | 1× external (`yinlong`) | **DO NOT USE** |
| `5` | RTX 4090 | `11,583 / 24,564` | `0%` | 1× external (`lusha`) — low util ≠ free | **DO NOT USE** |
| `6` | RTX 4090 | `16,157 / 24,564` | `0%` | 1× external (`lusha`) — low util ≠ free | **DO NOT USE** |
| `7` | RTX 4090 | `13,029 / 24,564` | `0%` | 1× external (`pengyu`) — low util ≠ free | **DO NOT USE** |

> [!IMPORTANT]
> Only **GPU 2** is confirmed idle at audit time (`1 MiB`, `0` processes). GPUs 3, 5, 6, and 7 show `0%` instantaneous utilization while holding `11.5–19.2 GiB` of external users' processes and are strictly off-limits. Every script must re-verify `nvidia-smi` + compute-app ownership immediately before launch.

---

## 2. Dataset Completeness, Image Decoding & Patient-Split Audit

### 2.1 MIMIC-CXR Processed Manifests (`<processed_root>/mimic_cxr/`)

| Split | File Size (B) | Manifest SHA-256 | Studies | Patients | Explicit CheXpert | Images Present / Ref | Missing Images | Decode Sample (`RGB`) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `train` | `247,682,246` | `5c724206f64be564e3840244a69a9c97a3e3cd61f5d0f1afbd80fae72ae3cb45` | `145,471` | `58,595` | `145,471` (`100%`) | `20,000 / 145,471` | `125,471` *(non-pilot)* | `50 / 50` OK (`0` fail) |
| `val` | `1,956,476` | `d411a721e05e8a631a5a591c60f62426953b47a1d4082ef9a35982e70a3b91e0` | `1,151` | `448` | `1,151` (`100%`) | **`1,151 / 1,151`** | **`0`** | `50 / 50` OK (`0` fail) |
| `test` | `3,941,731` | `d26fb8e1a219be1ecadc06ac343f36579ce7fe0c6dd4bcc824f75f658ad1b5f3` | `2,210` | `285` | `2,210` (`100%`) | **`2,210 / 2,210`** | **`0`** | `50 / 50` OK (`0` fail) |

- **MIMIC-CXR Patient-Level Split Integrity:** `train ∩ val = 0`, `train ∩ test = 0`, `val ∩ test = 0` (`strictly patient-disjoint`).
- **Test-Split Policy:** `test.jsonl` (`2,210` studies) is audited for integrity only and remains **strictly untouched** for final evaluation.

### 2.2 Frozen Pilot / Clean Training Manifests (`<outputs_root>/phase3a*/manifests/`)

| Manifest | SHA-256 | Studies | Patients | Overlap w/ `val` / `test` | Images Present / Ref | Missing | Decode Sample |
|---|---|---:|---:|---:|---:|---:|---:|
| `pilot_train_20k_seed2026.jsonl` | `7cc29c0065b9a1f7393d64a0e30a9831a4524990ea1fb160fdbce8d0f943cda1` | `20,000` | `8,094` | `0 / 0` | **`20,000 / 20,000`** | **`0`** | `50 / 50` OK |
| **`pilot_train_20k_b1_clean_seed2026.jsonl`** | **`7db744ff076850839e01d310fe403201a1e26187263bbaa14530da8ad347334f`** | **`19,842`** | **`8,080`** | **`0 / 0`** | **`19,842 / 19,842`** | **`0`** | `50 / 50` OK |
| `pilot_train_20k_b1_randomdrop_seed2026.jsonl` | `353100805bd0597ec84345e1709cfb40122d66ed95c8b7d99f1354a2726e43a1` | `19,842` | `8,073` | `0 / 0` | **`19,842 / 19,842`** | **`0`** | `50 / 50` OK |

### 2.3 IU X-Ray Raw Dataset Status (`<iu_root>`)

- **Raw source integrity:** `<iu_root>/annotation.json` and `<iu_root>/images/` are **100% intact** (`train = 2,069`, `val = 296`, `test = 590`; **`5,910 / 5,910` images present**, `0` missing, `30 / 30` decode OK).
- **Processed manifests (`<processed_root>/iu_xray/`):** Not yet materialized on `10.20.49.122` (`train.jsonl` / `val.jsonl` / `test.jsonl` absent).
- **Label-source limitation:** IU X-ray has **no** official explicit-negative CheXpert table (stored `0.0` is `merged_zero`, never an explicit negative under `factroute/data/label_semantics.py`). Phase 3B training and primary validation therefore operate exclusively on **MIMIC-CXR**; IU X-ray remains available for future report-generation transfer checks after `scripts/prepare_iu.py` is run.

### 2.4 Frozen Validation Evaluation Artifacts (`<outputs_root>/phase3a*/`)

| Artifact | Verified SHA-256 | Structure & Integrity |
|---|---|---|
| `mimic_cxr_val_sheet.json` | Canonical `ba794c35d97c799c79f8182e1875fa04982255ef1af2b65795163166215ee601` (file `21738e1e…`) | `1,151` studies (`1,131` label-bearing), `5,170` rows, `12,376` questions across 5 conditions (`correct_image`, `no_image`, `neutral_image`, `random_image`, `matched_opposite_image`). |
| `task_d2_indep_2x2_panel.json` | `7882b569b3efc763dd63da94025807e96953fe08f5049fb3f0c88674c4132844` | `52` matched pairs across `7` observations (`94` total panel patients, `strict_patient_disjoint_verified = True`), plus `30` B0 and `30` B1 natural self-erroneous openings. |
| `task_d1_ho96_panel.json` | `3944f1cc54c5a9529f8eb0b4f661d936096d492a10489740ebd4d28f77e7c69b` | `96` AP header-only diagnostic studies (historical Phase 3A++ panel, preserved untouched). |

---

## 3. Authoritative Label Sources & Per-Observation Supervision Audit

### 3.1 Label & Clinical Evaluator Files

| File | Location Key | Size (B) | SHA-256 |
|---|---|---:|---|
| Official MIMIC-CXR CheXpert table | `<mimic_official_dir>/mimic-cxr-2.0.0-chexpert.csv` | `9,335,780` | `efb1eac787b0b65fb40d8553c4d04861ea1899578c31c97844ba85c7d16ace1a` |
| CheXbert checkpoint | `<ckpt_zoo_dir>/stanford/chexbert/chexbert.pth` | `1,314,414,442` | `6550703c92d640e1e04d8105a7a185d76ece0f25fcbf033d292785bf22c0fde1` |
| BERT-base-uncased weights | `<ckpt_zoo_dir>/bert-base-uncased/` | Directory intact | Verified present |

### 3.2 Supervision Semantics Preserved (Audited `factroute/data/label_semantics.py`)

- **Explicit Positive (`1.0`):** Valid positive target (`y = 1` in binary visual BCE; `YES` in Fact QA).
- **Explicit Negative (`0.0` in `mimic-cxr-2.0.0-chexpert.csv`):** Valid negative target (`y = 0` in binary visual BCE; `NO` in Fact QA).
- **Uncertain (`-1.0`):** Masked (`m = 0`) from binary visual BCE; retained as `UNCERTAIN` only in generative Fact QA when configured (never folded into positive or negative).
- **Blank / Unmentioned / Unknown / Merged-Zero / Source-Conflict:** Strictly masked (`m = 0`), **never** converted to negative.
- **Rule Parser Status:** Human audit remains incomplete (`NOT_RUN`); unaudited rule-parser mentions are **never** used as ground truth for confirmatory training or confirmatory evaluation.

### 3.3 Exact Per-Observation Support on `B1-Clean` (`n = 19,842`) and `val` (`n = 1,151`)

| # | Observation | `B1-Clean` Pos | `B1-Clean` Exp. Neg | `B1-Clean` Unc | `B1-Clean` Masked | `val` Pos | `val` Exp. Neg | `val` Unc | Binary Visual Eligibility |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | `enlarged_cardiomediastinum` | `266` | `222` | `233` | `19,121` | `18` | `16` | `17` | Trainable & Eval (`core-10`) |
| 1 | `cardiomegaly` | `2,382` | `531` | `194` | `16,735` | `144` | `32` | `13` | Trainable & Eval (`core-10`) |
| 2 | `lung_opacity` | `3,947` | `232` | `319` | `15,344` | `201` | `8` | `12` | Trainable & Eval (`core-10`) |
| 3 | `lung_lesion` | `485` | `55` | `94` | `19,208` | `33` | `4` | `6` | Trainable & Eval (low val neg `n=4`) |
| 4 | `edema` | `1,889` | `1,118` | `1,020` | `15,815` | `127` | `71` | `62` | Trainable & Eval (`core-10`) |
| 5 | `consolidation` | `465` | `702` | `375` | `18,300` | `28` | `42` | `25` | Trainable & Eval (`core-10`) |
| 6 | `pneumonia` | `1,318` | `1,618` | `1,664` | `15,242` | `76` | `82` | `99` | Trainable & Eval (`core-10`) |
| 7 | `atelectasis` | `3,044` | `65` | `889` | `15,844` | `172` | `2` | `53` | Trainable & Eval (low val neg `n=2`) |
| 8 | `pneumothorax` | `654` | `1,698` | `62` | `17,428` | `32` | `111` | `5` | Trainable & Eval (`core-10`) |
| 9 | `pleural_effusion` | `3,083` | `1,081` | `495` | `15,183` | `207` | `63` | `23` | Trainable & Eval (`core-10`) |
| 10 | `pleural_other` | `109` | `8` | `47` | `19,678` | `3` | `0` | `2` | Trainable (very sparse neg `n=8`); **val binary AUROC undefined (`0` neg)** |
| 11 | `fracture` | `328` | `100` | `63` | `19,351` | `12` | `5` | `2` | Trainable & Eval (`core-10`, low val neg `n=5`) |
| 12 | `support_devices` | `3,564` | `188` | `26` | `16,064` | `201` | `11` | `2` | Trainable & Eval (`core-10`) |
| 13 | `no_finding` | `8,643` | **`0`** | `0` | `11,199` | `497` | **`0`** | `0` | **EXCLUDED from binary visual BCE (`0` explicit negatives; never auto-filled)** |

> [!WARNING]
> **Critical Label-Validity Finding:** Under audited explicit-negative semantics, `no_finding` has **0 explicit negatives** in both `B1-Clean` and `val` (`mimic-cxr-2.0.0-chexpert.csv` never emits `0.0` for `No Finding`). Consequently:
> 1. Binary visual supervision (`L_visual`) MUST mask out `no_finding` (retaining the 13 pathology channels `0..12` where both positive and negative support exist in train; never auto-converting blank cells to `0`).
> 2. Validation binary evaluation (`AUROC / AUPRC / balanced accuracy`) is well-defined on **12 observations** (`0..9, 11, 12`) and well-supported (`min(pos, neg) >= 5`) on the **10 core observations** matching Phase 3A++ (`0, 1, 2, 4, 5, 6, 8, 9, 11, 12`), while `pleural_other` and `no_finding` are explicitly reported as `undefined (single class)` with exact counts.

---

## 4. Verified MedGemma 1.5-4B-IT Architecture & Module Layout

Verified directly via `Gemma3Config` and meta-device instantiation of `Gemma3ForConditionalGeneration` on `transformers 5.8.0` (no assumptions):

- **Checkpoint Identity:** `<medgemma_dir>/config.json` — SHA-1 `e7fd455ed9ac13bd8f081a11e6ff8ff2356f0fda`, SHA-256 `300c724c2c1fcdea39f1e21865cb1b14a605f1e3bb5ef50550faaa48da944fc8`.
- **Total Parameters:** `4,300,079,472` (`vision_tower`: `416,866,032`, `multi_modal_projector`: `2,950,272`, `language_model`: `3,880,263,168`).
- **Tokenizer:** `vocab_size = 262,145`, `bos_token_id = 2`, `eos_token_id = 1` (generation EOS `[1, 106]`), `pad_token_id = 0`, `boi_token = "<start_of_image>"`, `full_image_sequence = True`.

### 4.1 Exact Submodule Names (Required for Algorithms A & C)

| Component | Exact Module Path Pattern (`transformers 5.8.0`) | Dimensions / Count |
|---|---|---|
| **Vision Encoder (`E_v`)** | `model.vision_tower.encoder.layers.{0..26}` (`SiglipVisionModel`) | `27` layers, `hidden_size = 1152`, `image_size = 896`, `patch_size = 14` → **`Z_v` shape `(B, 4096, 1152)`** |
| **Vision Linear Projections** | `model.vision_tower.encoder.layers.{i}.self_attn.{q_proj,k_proj,v_proj,out_proj}` and `...mlp.{fc1,fc2}` | `162` Linear layers (`27 × 6`); note attention output projection is **`out_proj`** (not `o_proj`), and path has **no** `.vision_model.` segment |
| **Multi-Modal Projector (`P`)** | `model.multi_modal_projector` (`Gemma3MultiModalProjector`): `avg_pool` (`AvgPool2d`), `mm_soft_emb_norm` (`Gemma3RMSNorm [1152]`), `mm_input_projection_weight` (`Parameter [1152, 2560]`) | Downsamples `64×64 = 4,096` patches → **`256` projected visual tokens of dim `2560`** (`(B, 256, 2560)`); projection weight is a raw `nn.Parameter` |
| **Language Model (`LM`)** | `model.language_model.layers.{0..33}.self_attn.{q,k,v,o}_proj`, `...mlp.{gate,up,down}_proj` | `34` layers, `hidden_size = 2560`, `238` Linear layers (matched by `LM_LORA_TARGET_REGEX`) |

---

## 5. Existing Checkpoints & Caches Audit (`<outputs_root>`)

- **Historical checkpoints intact (NEVER overwrite):**
  - `B1-Raw` (`seed2026`, `ckpt_final`, `ckpt_latest`, snapshots `313/625/938/1250`).
  - `B1-Clean` (`seed2026`, `ckpt_final` SHA-256 `85884a14…`, snapshots `310/620/930/1240`).
  - `B1-RandomDrop` (`seed2026`, `ckpt_final` SHA-256 `0ced39d8…`, snapshots `310/620/930/1240`).
- **Evaluation result caches (`<outputs_root>/cache/phase3a/`):** `36` `factroute-result-cache-v1` entries present (keyed with `torch 2.11.0+cu126` from historical `10.20.49.124` evaluations). Because `result_cache` hashes `library_versions`, fresh evaluations on `10.20.49.122` (`torch 2.6.0+cu124`) will cleanly populate separate `cu124` cache entries without cross-runtime contamination.
- **Visual feature caches (`.npz`):** `0` `.npz` feature caches currently exist on `10.20.49.122`; Phase 3B Stage C frozen probing will extract and hash-key fresh MedSigLIP feature caches under `<outputs_root>/phase3b/feature_cache/`.

---

## 6. Readiness Verdict & Recorded Scope Constraints

| Check | Status |
|---|---|
| Repository state (`main` @ `bbf4757`, clean) | **PASS** |
| MIMIC-CXR `pilot_20k` / `B1-Clean` / `B1-RandomDrop` / `val` / `test` images & decoding | **PASS** (`0` missing across all `23,361` mirrored images) |
| Patient-level split separation (`train`/`val`/`test` + panels) | **PASS** (`0` patient leakage) |
| Official CheXpert CSV, CheXbert, BERT, MedGemma 1.5-4B-IT | **PASS** |
| MedSigLIP & `Gemma3MultiModalProjector` module names verified | **PASS** |
| Confirmed idle GPU on `10.20.49.122` | **PASS** (`GPU 2` only — 1 card available; sequential execution required) |
| Full `145,471`-study MIMIC train image coverage | **SCOPE CONSTRAINT** (`125,471` non-pilot images absent on `10.20.49.122`; `B1-Extended` therefore operates as matched-step multi-pass report SFT on the `19,842` `B1-Clean` studies unless separate transfer authorization is granted) |
| VinDr-CXR independent image-truth test set | **NOT AVAILABLE / DO NOT DOWNLOAD WITHOUT APPROVAL** (remains evaluation-only; no external dataset downloaded) |
| Rule-based report parser human audit | **INCOMPLETE / BLOCKED** (unaudited parser outputs are never treated as confirmatory ground truth) |
