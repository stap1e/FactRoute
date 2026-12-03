# FactRoute Phase 3A++ — Clean SFT Baselines, Replication, Independent Evaluation & Stage B Protocol (Tasks E, F, G)

**Statuses:**
- **Task E deterministic training-only audit, derived manifests, configs, and `TaskCollator` readiness checks:** **`REMOTE_VERIFIED`**.
- **Task E training runs (`B1-Clean` and `B1-RandomDrop`, `~10.17` GPU-h):** **`PENDING_APPROVAL`** / **`NOT_RUN`** — NOT launched awaiting explicit budget authorization.
- **Task F VinDr-CXR evaluation-only integration & human parser audit:** **`BLOCKED`** / **`NOT_RUN`** — no restricted dataset downloaded; zero fabricated annotations.
- **Task F multi-seed replication (`seeds 1024, 42`) & Task G Stage B candidate arms:** **`PENDING_APPROVAL`** / **`NOT_RUN`**.

---

## 1. Task E — Clean SFT Baseline Protocol (`B1-Clean` vs. `B1-RandomDrop`)

### 1.1 Deterministic Training-Only Target Audit (`REMOTE_VERIFIED`)

Executed `build_pp_e_clean_manifests.py` (`e00103f`, exit `0`, CPU) strictly on the parent 20,000-study pilot training manifest (`pilot_train_20k_seed2026.jsonl`, SHA-256 `7cc29c00…43cda1`). Source annotation files were NEVER modified; no missing clinical text was hallucinated; validation and test splits were never read.

**Deterministic classification rule (conservative, clinical-content-preserving):**
1. Any target containing a clinical, anatomical, normality, or support-device term (`CLINICAL_CONTENT_RE`) is **ALWAYS KEPT** — strictly preserving all valid short normal reports (e.g., `"Compared to the prior study there is no significant interval change."` [60], `"Normal heart, lungs, pleura and mediastinal surfaces."` [3], `"No acute cardiopulmonary process."` [2], `"Cardiomediastinal contours are normal. Lungs and pleural surfaces are clear."` [5]).
2. Targets with **zero clinical content** are excluded ONLY if they are (a) empty or punctuation/de-id/function-word truncation stubs `≤ 3` words (`EXCLUDE_EMPTY`: `9` studies, e.g., `"."`, `"in"`, `"at the"`, `"<anon>"`), or (b) pure examination/technique header-only targets (`EXCLUDE_HEADER_ONLY`: `149` studies — `143` matching `\b(is|are)\s+submitted\b` `≤ 30` words + `6` pure exam headers `≤ 22` words).
3. Borderline unclassified targets remaining after audit: **`0 / 20,000`**.

| Category / Reason | Count (`n = 20,000`) | Share | Action |
|---|---:|---:|---|
| `KEEP_COMPLETE` (`complete_clinical_report`) | 19,742 | 98.71% | **Keep** |
| `KEEP_SHORT_CLINICAL` (`valid_short_clinical_or_normal`, `≤ 12` words) | 100 | 0.50% | **Keep (all valid normals preserved)** |
| `EXCLUDE_HEADER_ONLY` (`header_only_submitted`: 143; `header_only_exam_stub`: 6) | 149 | 0.745% | **Exclude in `B1-Clean`** |
| `EXCLUDE_EMPTY` (`corrupted_stub_le3w`) | 9 | 0.045% | **Exclude in `B1-Clean`** |
| **Total Excluded** (`138 AP / 1 img` + `20 PA / 1 img`) | **158** | **0.790%** | **Matched exactly in `B1-RandomDrop`** |

### 1.2 Derived Manifests, Exact Budget / Schedule Matching & Readiness Checks (`REMOTE_VERIFIED`)

Both derived manifests reside under `<outputs_root>/phase3a_pp/manifests/` with SHA-256 sidecars verified via `factroute.data.subsets.read_manifest`, and passed `16/16` real-image + real-MedGemma-tokenizer `TaskCollator` checks (`all_end_with_eot_106 = true`, `any_double_bos = false`):

| Arm | Manifest (`<outputs_root>/phase3a_pp/manifests/` or `phase3a/manifests/`) | SHA-256 (prefix) | Studies (`AP / PA`) | Patients | Est. Sup. Tokens (`Δ` vs. Raw / Clean) | Executed Opt. Steps (`accum=16`) | Scheduler Horizon / Warmup | Tail Unstepped | Status |
|---|---|---|---:|---:|---:|---:|---|---:|---|
| `B1-Raw` *(existing)* | `pilot_train_20k_seed2026.jsonl` | `7cc29c0065b9a1f7…` | 20,000 (`10,410 / 9,590`) | 8,094 | 1,507,015 (ref) | 1,250 | `1,250` / `62` | 0 | `PILOT_OBSERVED` |
| **`B1-Clean`** | `pilot_train_20k_b1_clean_seed2026.jsonl` | `7db744ff07685083…` | **19,842** (`10,272 / 9,570`) | 8,080 | 1,504,121 (`−0.19%` vs. Raw) | **1,240** | **`1,241` / `62`** | 2 | `PENDING_APPROVAL` |
| **`B1-RandomDrop`** | `pilot_train_20k_b1_randomdrop_seed2026.jsonl` | `353100805bd0597e…` | **19,842** (`10,272 / 9,570`) | 8,073 | 1,494,545 (`−0.64%` vs. Clean) | **1,240** | **`1,241` / `62`** | 2 | `PENDING_APPROVAL` |

**Prespecified optimizer & schedule accounting (`factroute/training/trainer.py`):**
- `Trainer` sets cosine `total_steps = ceil(19,842 / 16) = 1,241`, `warmup = int(0.05 × 1,241) = 62` (exact match to `B1-Raw`'s 62 warmup steps), and never steps the final 2-instance partial window, executing **`1,240` optimizer steps** (`−0.80%` vs. `B1-Raw`'s `1,250`).
- **`B1-Clean` vs. `B1-RandomDrop`** holds study count (`19,842`), projection balance (`10,272 AP / 9,570 PA`), image count (`19,842`), executed optimizer steps (`1,240`), scheduler horizon (`1,241`), warmup (`62`), backbone (MedGemma 1.5 4B IT), LoRA Setting A (`r=16`, `α=32`, dropout `0.05`), seed (`2026`), and evaluation protocol **100% identical**, isolating the causal effect of removing the `158` header-only/empty targets!
- Tracked path-free configs committed in repo: `configs/pilot/b1_clean_pilot20k.yaml` and `configs/pilot/b1_randomdrop_pilot20k.yaml` (`snapshot_steps: [310, 620, 930, 1240]`).

### 1.3 Preregistered Evaluation Endpoints & Cost Estimate (`PENDING_APPROVAL`, `NOT_RUN`)

Evaluated on the **full validation population** (`n = 1,131` label-bearing studies, `mimic_cxr_val_sheet.json` SHA-256 `ba794c35…`, identical greedy decoding `max_new_tokens=256`, `eos=[1,106]`, `bs=4`, CheXbert `bs=32`), comparing `B1-Clean`, `B1-RandomDrop`, `B1-Raw`, and `B0` on:
1. CheXbert 5-main & 14-all macro/micro F1, recall, precision (overall + AP/PA stratified).
2. AP header-only termination rate, top-3 exact & Jaccard-80 stock-report concentration, and mean report length.
3. Direct Fact QA (`correct_image`, `no_image`, `neutral_image`, `random_image`), cross-fitted affine logit scale $(a_k, b_k)$, `V_norm` / `V_raw` by polarity, and `pneumothorax`/`support_devices` AUROCs.
4. Matched-pair `YES`-vs.-`NO` log-odds `D_logodds`, `S_prob`, pairwise ranking accuracy, and non-target disturbance with dependence-aware dyadic CIs.
5. Conflict-prefix robustness (2×2 independent panel + Phase 3A+ `conflict_prefix`).

| Budget Line (Once Approved — DO NOT LAUNCH Before Approval) | Est. GPU-h |
|---|---:|
| `B1-Clean` 1-epoch training (`19,842` studies, `1,240` steps, measured `0.569 s/inst`) | `3.21` |
| `B1-RandomDrop` 1-epoch training (`19,842` studies, `1,240` steps) | `3.21` |
| Full-val endpoint evaluation (`1,131` studies: QA + loss + gen + CheXbert), 2 arms (`2 × 1.72`) | `3.44` |
| Conflict-prefix / 2×2 robustness probe, 2 arms (`2 × 0.15`) | `0.30` |
| **Total Proposed Task E Budget** | **`~10.17` GPU-h** (`PENDING_APPROVAL`) |

**Exact launch commands (staged, NOT executed):**
```bash
# B1-Clean (Card A, idle 0 MiB)
CUDA_VISIBLE_DEVICES=<gpu_a> python scripts/train.py \
  -c configs/pilot/b1_clean_pilot20k.yaml \
  --studies-file <outputs_root>/phase3a_pp/manifests/pilot_train_20k_b1_clean_seed2026.jsonl

# B1-RandomDrop (Card B, idle 0 MiB)
CUDA_VISIBLE_DEVICES=<gpu_b> python scripts/train.py \
  -c configs/pilot/b1_randomdrop_pilot20k.yaml \
  --studies-file <outputs_root>/phase3a_pp/manifests/pilot_train_20k_b1_randomdrop_seed2026.jsonl
```

---

## 2. Task F — Independent Visual Evaluation (VinDr-CXR) & Paired Replication Plan

### 2.1 VinDr-CXR Evaluation-Only Readiness (`BLOCKED` / `NOT_RUN`, Zero Downloads)

- **Access & license:** Credentialed PhysioNet v1.0.0 + CITI training + PhysioNet Credentialed Health Data License 1.5.0 / DUA (user must authorize; test split only: `3,000` PA DICOMs, `31.3 GB`). Never used for training, early stopping, or HPO.
- **Provenance & projection:** 5-radiologist consensus on test set (3 readers + 2 senior adjudicators); **100% PA** — MUST be compared strictly against **MIMIC-CXR PA-only** validation (`n = 526`), never mixed AP+PA!
- **Ontology & negative-label semantics:** Primary direct categories (`cardiomegaly`, `pleural_effusion`, `lung_opacity`, `pneumothorax`, `consolidation`, `atelectasis`, `pneumonia` [global], `no_finding`); partial secondary (`lung_lesion` = Nodule/Mass, `pleural_other` = Pleural thickening, `fracture` = Rib+Clavicle); excluded/unmappable (`support_devices` unmapped, `edema` 1 train case, `enlarged_cardiomediastinum` concept-shifted, plus 14 unmapped VinDr labels never imputed as negatives). Consensus `0` = "not marked present," NOT verified explicit negation — report metrics under both all-`0` and `No finding == 1` pools plus a 100-image human explicit-absence check. Always keep **independent radiologist image correctness** separate from MIMIC **report-derived agreement**, and record MedGemma pretraining-overlap uncertainty.

### 2.2 Paired Multi-Seed Replication Recommendation (`seeds 1024, 42` — `PENDING_APPROVAL`, `NOT_RUN`)

- **Decision rule after Task E (`seed = 2026`) finishes:**
  - If `B1-Clean` eliminates the AP header-only trap (`< 1%` vs. `B1-RandomDrop` `~15%`) and substantially lifts AP CheXbert F1 while leaving logit compression, prior shift, and conflict-prefix override intact: **promote `B1-Clean` as the primary canonical SFT baseline**, replicate `B1-Clean` across seeds `1024` and `42` (`~6.4` GPU-h train + `~3.4` GPU-h eval), and run a **paired `B1-Raw` vs. `B1-Clean` 3-seed comparison** ONLY if quantifying seed-to-seed variance of the header-only trap is needed for the paper's H7 ablation (`+6.5` GPU-h train if both arms replicated; recommend replicating `B1-Clean` first, then `B1-Raw` only if H7 is a headline claim).
  - If `B1-Clean` fails to suppress AP header-only termination (`> 5%`), halt and investigate remaining non-`"submitted"` AP templates before multi-seed replication.
- **Human report-parser audit:** Remains explicitly **`BLOCKED` / `NOT_RUN`** (100-mention precision sample + 100-report blind recall sample); zero human annotations fabricated.

---

## 3. Task G — Exploratory Hypotheses H7–H10 & Future Stage B Design (`NOT_RUN`)

Original research hypotheses **H0–H6** remain preserved untouched. Four new **exploratory hypotheses (H7–H10)** formalize the next scientific direction:

| ID | Exploratory Hypothesis | Core Mechanism / Test | Current Status |
|---|---|---|---|
| **H7** | *Local Supervision Amplification* | Rare global target anomalies (`0.79%`) with extreme local conditional probability (`P_data(EOT \| header) = 98.2%`) and clinical-stratum enrichment (`AP_HO`) induce disproportionate greedy termination failures; removing those `158` targets (`B1-Clean` vs. `B1-RandomDrop`) eliminates the header trap without altering valid normal reports. | Observational support (Task B); causal test **`PENDING_APPROVAL`** (Task E) |
| **H8** | *Semantic Discrimination Preservation Despite Logit-Scale Changes* | Report SFT compresses Fact QA logits (`a_k ≈ 0.21`) and shifts observation priors (`R²_oof = 0.890`), while largely preserving within-observation visual ranking on high-support balanced findings (`TOST ≤ 0.022–0.041`) alongside selective AP/view-confounded degradation (`pneumothorax`, `Δ = −0.088`). | **`PILOT_OBSERVED`** (Task C; needs clean baseline + VinDr-CXR) |
| **H9** | *Textual Override of Visual Evidence* | Report SFT increases vulnerability to conflicting or erroneous textual prefixes (both external and self-generated), causing textual context to override preserved visual evidence in generation and Fact QA (`IPW conflict F1: B1 0.027 vs. B0 0.201`). | Partially **`PILOT_OBSERVED`** (Phase 3A+ D1); independent 2×2 test **`BLOCKED`** on GPUs (Task D) |
| **H10** | *Evidence-Grounded Expression Through Context-Aware Supervision* | Interleaving context-conditioned visual fact supervision `(Image, Report Context, Fact Question) → Image-supported Fact State` across neutral, consistent, conflicting, and self-generated contexts preserves visual fact decisions under textual conflict without weakening `B1-Clean`. | **`NOT_RUN`** (Stage B candidate, requires separate approval) |

### Future Stage B Fair Comparison Family (`PENDING_APPROVAL`, `NOT_RUN`)

- **Corrected gating:** H3 gates **selective supervision routing and H4 ONLY**; H3 does **NOT** scientifically gate independent Fact QA (`B2`), context-conditioned Fact QA (`H10`), or counterfactual experiments (`CF-*`). **M4 and adaptive routing remain deferred.**
- **Planned comparison arms (after `B1-Clean` validation):**
  1. **Validated `B1-Clean`** (3 seeds: `2026`, `1024`, `42`).
  2. **Compute-matched `B1-Clean-Extended`** (single-pass patient-disjoint superset matching auxiliary optimizer steps/GPU-h).
  3. **`B2` (Ordinary Fact QA):** `B1-Clean` report stream + balanced `(Image, Question) → Fact State`.
  4. **`B2-Ctx` (Context-Conditioned Fact QA — H10 candidate):** `B1-Clean` report stream + balanced `(Image, Report Context, Question) → Image-supported Fact State` sampled over neutral, consistent, conflicting, and self-generated draft prefixes (training strictly on training-split contexts/labels!).
  5. **`CF-Matched-QA`:** `B1-Clean` + matched-pair Fact QA without ranking loss.
  6. **`CF-Matched` / `CF-Random` / `CF-Shuffle`:** Counterfactual ranking arms, if justified by `B2` / `B2-Ctx` visual-selectivity gaps. (`B5` stays deferred with its original definition.)
