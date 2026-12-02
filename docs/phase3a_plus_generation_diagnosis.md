# FactRoute Phase 3A+ — Report Generation Failure Diagnosis (Task B)

**Status:** **`PILOT_OBSERVED`** (post hoc, single-seed `seed=2026`, MIMIC-CXR validation split, report-derived references); pipeline and code checks **`REMOTE_VERIFIED`**.

**Core Verdict:** Neither observed generation failure mode (premature post-header termination nor stock-report concentration) is caused by an implementation bug in FactRoute's collator, chat template, label masking, stop tokens, or batched left-padding. Both are **learned generation behaviors** produced by greedy decoding over a 1-epoch report-SFT model trained on MIMIC-CXR `FINDINGS` targets that contain an upstream view-asymmetric subset of header-only reports (1.26% of AP vs. 0.20% of PA) alongside high-frequency normal report templates.

---

## 1. Collator, Template, Stop-Token, and Batching Audit (`REMOTE_VERIFIED`)

| Check | Scope & Method | Observed Result | Verdict |
|---|---|---|---|
| `TaskCollator` label masking (`diag_b_cpu.py`) | 10 AP header-only + 10 normal studies from `pilot_train_20k_seed2026` through real MedGemma processor & `TaskDataset` | 20/20 end with exact supervised tail `[…, 236761 ('.'), 106 ('<end_of_turn>'), 107 ('\n')]`; **0/20** double-`<bos>`; **256** image tokens per study (`token_type_ids == 1`) | No collator or mask defect |
| Actual termination token IDs (`diag_b_gpu.py`) | 60-study stratified panel × 5 checkpoints (`bs=1`, `output_scores=True`) | **100% (240/240)** of trained-checkpoint (`step0313–1250`) stops occur on `<end_of_turn>` (ID `106`); **0/240** on `<eos>` (ID `1`, mean `P(1) ≤ 5×10⁻⁵`) | Stop-token logic clean |
| `batch_size=1` vs. `batch_size=4` left-padding (`diag_b_gpu.py`) | Same 60-study panel (24 AP HO failures, 18 AP non-HO, 18 PA) at `step0625` and `step1250` | `step0625`: `ho_bs1=32`, `ho_bs4=31` (`31` shared); `step1250`: `ho_bs1=23`, `ho_bs4=24` (`23` shared; **59/60 = 98.3%** HO agreement with cached endpoint; `bs4` exact-string match `59/60`) | Left-padding/batching is NOT the cause |
| Truncation during training (`run_meta.json`) | Full 20,000-study B1 training run (`sft_max_length=896`) | `n_truncated = 0`, `skipped_batches = 0` | No training truncation artifact |

Note: bf16 non-associativity across batch sizes still changes exact wording on multi-sentence continuations (`exact_string_match = 30/60` at `step0625`, `21/60` at `step1250`), confirming Phase 3A's decision to pin `batch_size=4` in the evaluation cache key.

---

## 2. Failure Mode 1 — Premature Termination Immediately After the Examination Header

### 2.1 Root Cause in Upstream Training Targets (`diag_b_cpu.py`)

Auditing the 20,000-study pilot training manifest (`pilot_train_20k_seed2026.jsonl`) and the read-only upstream Chen et al. MIMIC-CXR `annotation.json` reveals a **6.4× AP-vs.-PA asymmetry** in header-only `FINDINGS` targets:

| Corpus / Stratum | Total Studies | `≤ 10` words | Header-Only Targets | Header-Only Rate | Starts with Technical Header |
|---|---:|---:|---:|---:|---:|
| Source Chen `annotation.json` (`train`, read-only) | 145,471 | 1,940 (`≤ 12w`, 1.33%) | 935 (`"is submitted"` `≤ 15w`) | 0.64% | — |
| Source Chen `annotation.json` (`val`, read-only) | 1,151 | 26 (`≤ 12w`, 2.26%) | 11 (`"is submitted"` `≤ 15w`) | 0.96% | — |
| Pilot 20k train — **AP** | 10,410 | 81 | **131** | **1.258%** | 2,057 (19.76%); 744 `"Portable AP…"` (**52/744 = 7.0%** single-sentence!) |
| Pilot 20k train — **PA** | 9,590 | 13 | **19** | **0.198%** | 2,726 (28.43%); 4 `"Portable AP…"` |

In MIMIC-CXR, portable AP radiographs frequently contain only the acquisition header in `FINDINGS` (e.g., `"Portable AP upright chest radiograph ___ at ___ is submitted."`, which is the **#9 most common normalized template in the entire 20,000-study training set**, `16` exact template occurrences) because clinical observations were placed in `IMPRESSION`, which Chen's `annotation.json` omits.

### 2.2 Mechanistic Proof of a Two-Stage Learned Termination Trap (`diag_b_gpu.py`)

Evaluating all five checkpoints (`step0000–1250`) on the 60-study panel with (a) free `bs=1` generation and (b) teacher-forced next-token probing immediately after two fixed canonical headers uncovers a **two-stage mechanism**:

| Checkpoint | Free `val_monitor` AP HO Rate (`n=256`) | Panel `bs=1` HO Rate (`ap_ho_fail`, `n=24`) | Canonical AP Header Probe `"…is submitted."` (`n=60`): `top1=<end_of_turn>` / `mean P(106)` / `margin` | Canonical PA Header Probe `"PA and lateral…provided."` (`n=60`): `top1=<end_of_turn>` / `mean P(106)` / `margin` |
|---|---:|---:|---|---|
| `step0000` (B0) | 0.00% (0/256) | 0.0% (0/24) | 0.0% / `0.0000` / **`−13.60` nats** | 0.0% / `0.0000` / **`−13.38` nats** |
| `step0313` (25%) | 0.78% (2/256) | 4.2% (1/24) | **100.0%** / **`0.9864`** / **`+5.10` nats** | 0.0% / `0.0129` / `−3.90` nats |
| `step0625` (50%) | **27.34%** (70/256) | **100.0%** (24/24) | **100.0%** / **`0.9856`** / **`+4.51` nats** | 0.0% / `0.0109` / `−4.30` nats |
| `step0938` (75%) | 2.73% (7/256) | 12.5% (3/24) | **100.0%** / **`0.9542`** / **`+3.58` nats** | 0.0% / `0.0032` / `−5.44` nats |
| `step1250` (100%) | **16.41%** (42/256) | **95.8%** (23/24) | **100.0%** / **`0.9858`** / **`+4.67` nats** | 0.0% / `0.0038` / `−5.50` nats |

*(Margin = `logit(<end_of_turn>) − max_{v ∉ {1, 106}} logit(v)`. Full-val `step1250` AP HO rate: `96/605 = 15.87%`; PA HO rate: `0/526 = 0.00%`.)*

1. **Stage 1 (Armed termination trap by step 313):** Within the first 25% of one epoch, `logit(<end_of_turn>)` after `"Portable AP upright chest radiograph ___ at ___ is submitted."` shifts by **+18.7 nats** (`−13.60 → +5.10`), causing **100.0% (60/60)** immediate `<end_of_turn>` termination across ALL radiographs (even PA studies when probed with that prefix!). By contrast, the canonical PA header remains at `−3.90` to `−5.50` nats (`0.0%` stop), creating a **10.2-nat chasm** at `step1250`.
2. **Stage 2 (Opening-token entry explains the non-monotonic oscillation):** Why did free-generation HO rate oscillate `0.8% → 27.3% → 2.7% → 16.4%` across steps `313 → 625 → 938 → 1250` even though the trap was 100%-armed at every step? Because whether greedy decoding enters `"Portable…"` at token 0 (vs. `"The…"` / `"As…"` / `"Lung…"`) fluctuates around the argmax boundary across checkpoints; whenever token 0 enters `"Portable…"`, it completes `"is submitted."` and hits the 98.6% `<end_of_turn>` wall.
3. **Late-stage LoRA phase cliff (cross-reference Task D2):** Scaling `ckpt_final` as `W(α) = W_base + α ΔW_LoRA` shows `HO_ap = 0.000` for `α ∈ {0.0, 0.25, 0.50}`, jumping abruptly to `0.163` at `α = 0.75` and `0.525` at `α = 1.00` (on the AP-HO-enriched 160-study panel), confirming an abrupt greedy-decoding phase transition in the last quarter of update magnitude.

### 2.3 Diagnostic-Only `min_new_tokens=30` Intervention (`diag_b_gpu.py`)

**Strict caveat:** `min_new_tokens=30` is a **post-hoc diagnostic intervention ONLY** — it does **not** alter the Phase 3A decoding protocol and must **not** be treated as a complete or deployable solution.

Running `step1250` (`batch_size=4`, `max_new_tokens=256`, `min_new_tokens=30`) on **all 96** `step1250` AP header-only studies (`ref_5main_positives = 127`) tests whether those radiographs lost visual signal or were merely cut off by the `<end_of_turn>` trap:

| Evaluation Scope & Condition | Mean Words | Unique / Stock Normal | 5-Main Macro F1 | 5-Main Micro F1 | 5-Main Micro Recall | 5-Main Micro Prec | 14-All Macro / Micro F1 |
|---|---:|---|---:|---:|---:|---:|---:|
| **96 HO studies** — B0 (`step0000`) | 71.6 | — | 0.3554 | 0.5704 | 0.6220 (79/127) | 0.5267 | 0.2941 / 0.5679 |
| **96 HO studies** — B1 original (`step1250`) | 9.8 | 0% clinical | 0.0000 | 0.0000 | 0.0000 (0/127) | 0.0000 | 0.0000 / 0.0000 |
| **96 HO studies** — B1 `min_new_tokens=30` *(diag)* | **49.0** (ref 51.3) | **96/96 unique**, **0.0% stock normal**, `0` HO | **0.3644** | **0.5158** | **0.4488** (57/127) | **0.6064** | **0.2330 / 0.4496** |
| **Full val (1,131)** — B0 (`step0000`) | 57.0 | — | 0.3448 | 0.5394 | 0.5847 | 0.5006 | 0.3160 / 0.5315 |
| **Full val (1,131)** — B1 original (`step1250`) | 27.9 | 36.3% top-3 | 0.2495 | 0.4244 | 0.3249 | 0.6117 | 0.2428 / 0.4301 |
| **Full val (1,131)** — B1 w/ `minlen=30` on 96 HO *(attrib.)* | — | — | **0.3060** (+0.0565) | **0.4873** (+0.0629) | **0.4054** | **0.6106** | **0.2726 / 0.4716** |

**Key scientific insight:** Blocking `<end_of_turn>` for 30 tokens on the 96 AP header-only studies produces **96/96 distinct, clinically grounded reports** (`0%` boilerplate, `49.0` words vs. reference `51.3`) whose 5-main macro F1 (**0.3644**) matches/exceeds B0 (**0.3554**) at higher precision (**0.6064** vs. **0.5267**). On full validation (`n=1,131`), premature header-only termination alone accounts for **59.3%** (`+0.0565 / 0.0953`) of the 5-main macro-F1 drop and **54.7%** (`+0.0629 / 0.1150`) of the 5-main micro-F1 drop. Visual evidence on those 96 AP scans was **not** destroyed; it was truncated before expression. (Task D1 independently corroborates this: replacing `"…is submitted."` with an 8-word zero-leakage AP header raises B1's continuation-only 5-main F1 on `ap_ho_fail` from `0.0333 / 0.0444` to `0.4456 / 0.6047`.)

---

## 3. Failure Mode 2 — Repetitive Stock-Report Concentration & Under-Reporting (`diag_b_cpu.py`)

Even after accounting for all 96 header-only studies, **~41–45%** of B1's CheXbert drop remains (`0.3060` vs. B0 `0.3448`; micro recall `0.4054` vs. B0 `0.5847` alongside +11.0 pp higher precision `0.6106` vs. `0.5006`).

### 3.1 Exact, Near-Duplicate, and Training-Template Concentration (`n = 1,131` Full Val)

| Output Set | Unique Exact Norm. | Entropy (bits) | Top-1 Exact | Top-3 Exact | Top-10 Exact | Jaccard-0.80 Clusters | Top-3 Cluster Share | Top-10 Cluster Share | Mean Words |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Reference reports (`val`, `n=1,131`) | 1,095 | 10.051 | 0.97% | 2.65% | 5.22% | 1,041 | 3.10% | 6.28% | 48.77 |
| Pilot 20k training targets (`n=20,000`) | 18,707 | — | 0.73% | 1.93% | 2.85% | — | — | 2.87% (templ.) | 49.00 |
| B0 (`step0000`, `n=1,131`) | 750 | 8.248 | 13.17% | 21.49% | 31.12% | 585 | 34.04% | 39.52% | 56.99 |
| **B1 (`step1250`, `n=1,131`)** | **555** | **6.986** | **17.33%** | **36.25%** | **43.86%** | **451** | **43.94%** | **52.34%** | **27.86** |

Notice that B0 already exhibited substantial greedy-decoding mode concentration on normal scans (`21.5%` exact top-3, `34.0%` top-3 Jaccard-0.80 clusters), which B1 further sharpened to **`36.3%` exact top-3** and **`43.9%` top-3 Jaccard-0.80 clusters** while cutting mean report length in half (`57.0 → 27.9` words).

### 3.2 Top-5 B1 Generated Templates vs. 20k Training Prevalence

| Rank | B1 Val Count (`n=1,131`) | B1 Val Share | Words | Header-Only? | 20k Train Exact / Template Share | Amplification Factor | Normalized Template Preview |
|---:|---:|---:|---:|---|---:|---:|---|
| 1 | 196 | 17.33% | 21 | No | 0.490% (98/20k) | **35.4×** | `"the lungs are clear without focal consolidation no pleural effusion or pneumothorax is seen the cardiac and mediastinal silhouettes are unre[markable]"` |
| 2 | 183 | 16.18% | 15 | No | 0.140% (28/20k) | **115.6×** | `"the lungs are clear the cardiomediastinal silhouette is within normal limits no acute osseous abnormalities"` |
| 3 | 31 | 2.74% | 21 | No | 0.095% (19/20k) | **28.9×** | `"the lungs are clear without focal consolidation no pleural effusion or pneumothorax is seen the cardiac and mediastinal silhouettes are stab[le]"` |
| 4 | 22 | 1.95% | 11 | No | 0.310% (62/20k) | **6.3×** | `"compared to the prior study there is no significant interval change"` |
| 5 | 17 | 1.50% | 10 | **Yes** | 0.080% (16/20k templ.) | **18.8×** | `"portable ap upright chest radiograph <anon> at <time> is submitted"` |

### 3.3 Stratification by Failure Stratum, Projection, and Clinical Observation (`step1250`, `n = 1,131`)

#### By Failure Stratum

| Stratum | `n` (Share) | Mean Words | Ref 5-Main Pos | Pred 5-Main Pos | TP | 5-Main Omission Rate | 5-Main Macro F1 | 5-Main Micro F1 / R / P |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| All validation | 1,131 (100%) | 27.86 | 708 | 376 | 230 | 67.5% | 0.2495 | 0.4244 / 0.3249 / 0.6117 |
| Header-only (all AP) | 96 (8.5%) | 9.84 | **127** | 0 | 0 | **100.0%** | 0.0000 | 0.0000 / 0.0000 / 0.0000 |
| Top-3 stock normal | 410 (36.3%) | 18.32 | **56** | 0 | 0 | **100.0%** | 0.0000 | 0.0000 / 0.0000 / 0.0000 |
| Non-stock & non-header | 625 (55.3%) | 36.88 | 525 | 376 | 230 | **56.2%** (B0: 39.6%) | **0.2970** (B0: 0.3494) | **0.5105** / 0.4381 / **0.6117** |

#### By Projection (`AP` vs. `PA`, Endpoint `n=1,131` and Monitor Trajectory `n=492`)

| Split / Checkpoint | View | `n` | Mean Words (Ref) | Header-Only | Top-3 Stock | 5-Main Macro F1 | 5-Main Micro F1 (R / P) |
|---|---|---:|---:|---:|---:|---:|---|
| Full val `step0000` (B0) | **AP** | 605 | 67.4 (53.1) | 0.00% (0) | 6.61% | **0.3485** | **0.5385** (0.598 / 0.490) |
| Full val `step0000` (B0) | **PA** | 526 | 45.1 (43.7) | 0.00% (0) | 38.59% | **0.3228** | **0.5421** (0.548 / 0.537) |
| Full val `step1250` (B1) | **AP** | 605 | 30.8 (53.1) | **15.87%** (96) | 17.52% | **0.2297** (`−0.1188`) | **0.3924** (0.296 / 0.581) |
| Full val `step1250` (B1) | **PA** | 526 | 24.5 (43.7) | **0.00%** (0) | **57.80%** | **0.3133** (`−0.0095`) | **0.5084** (0.404 / **0.685**) |
| Monitor `step0000` → `step1250` | **AP** | 256 | 62.8 → 28.2 (51.4) | 0.0% → 16.4% | 7.0% → 27.7% | **0.3606 → 0.2045** | 0.5755 → 0.3430 |
| Monitor `step0000` → `step1250` | **PA** | 236 | 45.1 → 25.6 (45.7) | 0.0% → 0.0% | 38.6% → 53.4% | **0.3381 → 0.3415** | 0.5672 → 0.5595 (P 0.576 → **0.712**) |

Crucially, on **PA radiographs**, B1 never suffers header-only termination (`0/526`), improves precision dramatically (`0.537 → 0.685` full val; `0.576 → 0.712` monitor), and moves full-val CheXbert macro F1 by only **`−0.0095`** (`0.3228 → 0.3133`, vs. `−0.1188` on AP — a **12.5× AP-vs.-PA asymmetry**!; monitor PA macro F1 is `0.3415` vs. B0 `0.3381`). Top-3 normal stock reports are concentrated primarily on `no_finding`-positive studies (`186/266 = 69.9%` of `no_finding` references vs. B0 `51.1%`) and subtle/focal findings (`fracture` `38.5%`, `enlarged_cardiomediastinum` `21.3%`, `pleural_other` `20.7%`, `lung_lesion` `20.6%`, `lung_opacity` `18.6%`, `atelectasis` `15.4%`, `cardiomegaly` `12.3%`), whereas severe/acute AP findings (`edema` `23.4%`, `pneumothorax` `20.7%`, `pleural_effusion` `19.4%`, `pneumonia` `17.9%`, `support_devices` `16.8%`, `cardiomegaly` `15.5%`) are predominantly lost to **AP header-only termination**.

#### Per-Observation Breakdown at `step1250` (`n = 1,131`)

| Observation | `ref_pos` | B0 Recall | B1 Recall | B1 Header-Only Rate | B1 Top-3 Stock Rate |
|---|---:|---:|---:|---:|---:|
| `pleural_effusion` | 258 | 0.826 | 0.450 | **19.4%** (50) | 3.9% (10) |
| `cardiomegaly` | 252 | 0.528 | 0.381 | **15.5%** (39) | 12.3% (31) |
| `edema` | 111 | 0.595 | 0.162 | **23.4%** (26) | 0.9% (1) |
| `enlarged_cardiomediastinum` | 61 | 0.033 | 0.000 | 13.1% (8) | **21.3%** (13) |
| `consolidation` | 26 | 0.000 | 0.000 | 15.4% (4) | 3.8% (1) |
| `support_devices` | 309 | 0.835 | 0.650 | **16.8%** (52) | 2.3% (7) |
| `lung_opacity` | 291 | 0.326 | 0.137 | 11.7% (34) | **18.6%** (54) |
| `atelectasis` | 253 | 0.372 | 0.206 | 12.3% (31) | **15.4%** (39) |
| `lung_lesion` | 63 | 0.159 | 0.079 | 12.7% (8) | **20.6%** (13) |
| `pneumonia` | 39 | 0.128 | 0.077 | **17.9%** (7) | 15.4% (6) |
| `pneumothorax` | 29 | 0.069 | 0.172 | **20.7%** (6) | 6.9% (2) |
| `pleural_other` | 29 | 0.000 | 0.000 | 6.9% (2) | **20.7%** (6) |
| `fracture` | 26 | 0.000 | 0.000 | 0.0% (0) | **38.5%** (10) |
| `no_finding` | 266 | 0.801 | 0.846 | 3.4% (9) | **69.9%** (186) |

---

## 4. Synthesis: Implementation Defect vs. Learned Behavior

- **Implementation defect:** **Ruled out** (`REMOTE_VERIFIED`). Collator masking, `<end_of_turn>` stop handling, tokenization, zero training truncation, and `bs=1` vs. `bs=4` parity all pass.
- **Learned generation behavior:** **Confirmed** (`PILOT_OBSERVED`, post hoc). B1's `-0.095` 5-main macro-F1 drop decomposes into:
  1. **~59% from an upstream-target AP header-only trap** (`1.26%` of AP training targets → `+4.67` nat `<end_of_turn>` margin after `"is submitted."`), where clinical visual evidence remains intact and immediately recoverable once forced past the header.
  2. **~41% from conservative shortening and stock-normal mode amplification** (`57.0 → 27.9` words, `top-3 = 36.3%`, precision up `+11.1 pp` while recall drops `-17.9 pp` even outside header-only failures), driven by greedy decoding over MIMIC-CXR's high-prior normal templates.
