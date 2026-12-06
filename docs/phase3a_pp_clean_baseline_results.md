# FactRoute Phase 3A++ — Controlled Clean SFT Baseline Training & Four-Way Validation Results (Tasks D & E)

**Status:** **`PILOT_OBSERVED`** (single-seed `seed = 2026` controlled intervention on MIMIC-CXR validation `n = 1,131`; report-derived CheXbert / CheXpert references are weak supervision, not independent image truth — do not treat a single-seed run as definitive scientific confirmation).  
**Training Host (`Task D`):** `10.20.49.122` (`nudt`, Cards 5 & 6, RTX 4090 24 GB, `torch 2.6.0+cu124`, locked protocol commit `88aaf65`).  
**Evaluation Host (`Task E`):** `10.20.49.124` (`ubuntu`, Cards 0 & 1, RTX 4090 24 GB, `torch 2.11.0+cu126`, commit `2bc848d`) — **user-authorized deviation** because all 8 GPUs on `10.20.49.122` were occupied by external users after Task D completed; both trained LoRA adapters were transferred via authorized `rsync` with bit-exact SHA-256 verification and all Task E outputs were mirrored back to `10.20.49.122`. Evaluating all four arms (`B0`, `B1-Raw`, `B1-Clean`, `B1-RandomDrop`) on the identical `10.20.49.124` `torch 2.11.0+cu126` stack also eliminates cross-server inference kernel variance across every four-way comparison.  
**Combined Tasks D + E GPU Cost:** **`10.3378` GPU-h** (`6.4377` train + `3.9001` eval/probes — strictly within the authorized `11.0` GPU-h ceiling).

---

## 1. Task D — Controlled SFT Baseline Training Summary (`B1-Clean` vs. `B1-RandomDrop`)

Both treatment arms were launched **after** locking the verified pre-training audit (`docs/phase3a_pp_clean_baseline_protocol.md` §4, commit `88aaf65`) using identical MedGemma 1.5-4B-IT (`config.json` SHA-1 `e7fd455ed9ac13bd`), LoRA Setting A (`r = 16`, `α = 32`, dropout `0.05`, `29,802,496 / 4,329,881,968 = 0.688%` trainable, `trainable_feature_path = []`), AdamW (`lr = 1e-4`, `wd = 0.01`, `clip = 1.0`, cosine horizon `1,241`, warmup `62`), effective batch `16` (`bs = 1 × accum = 16`), `seed = 2026`, `1` epoch, `1,240` executed optimizer steps, and zero auxiliary losses:

| Training Metric | `B1-Raw` *(historical `124`)* | **`B1-Clean` (`122` Card 5)** | **`B1-RandomDrop` (`122` Card 6)** |
|---|---:|---:|---:|
| Git commit at launch | `70ebb78` | **`88aaf65`** | **`88aaf65`** |
| Manifest SHA-256 (prefix) | `7cc29c0065b9a1f7…` | **`7db744ff07685083…`** | **`353100805bd0597e…`** |
| Studies (`AP / PA`) / Patients | 20,000 (`10,410 / 9,590`) / 8,094 | **19,842 (`10,272 / 9,570`) / 8,080** | **19,842 (`10,272 / 9,570`) / 8,073** |
| Executed steps / Micro-batches / Tail | `1,250` / `20,000` / `0` | **`1,240` / `19,842` / `2`** | **`1,240` / `19,842` / `2`** |
| Supervised tokens (`sup_tokens`) | `1,507,015` | **`1,504,121`** (`+0.64%` vs. RDrop) | `1,494,545` |
| Truncated / Skipped / Non-finite grads | `0 / 0 / 0` | **`0 / 0 / 0`** | **`0 / 0 / 0`** |
| Wall time / GPU-hours | `11,641.9 s` (`3.2339`) | **`11,507.3 s` (`3.1965`)** | **`11,668.3 s` (`3.2412`)** |
| Peak VRAM | `10,716 MiB` (`10.47 GB`) | **`10,714 MiB` (`10.46 GB`)** | **`10,715 MiB` (`10.46 GB`)** |
| Mean loss (`first 50` / `overall` / `last 100`) | `1.8539 / 1.0467 / 0.9625` | **`1.8573 / 1.0451 / 0.9698`** | `1.8405 / 1.0461 / 0.9515` |
| Grad norm (`median` / `p95` / `clip > 1.0`) | `1.101 / 1.443 / 87.2%` | **`1.098 / 1.393 / 88.9%`** | `1.103 / 1.420 / 88.1%` |
| Final LR (`step 1` → `max` → `final`) | `1.61e-6 → 1e-4 → 0` | **`1.61e-6 → 1e-4 → 1.78e-10`** | **`1.61e-6 → 1e-4 → 1.78e-10`** |
| `ckpt_final` SHA-256 (`119,280,712 B`) | `09b5e9e46380760b…` | **`85884a14dc15f0b2…`** | **`0ced39d8047a55a8…`** |
| Snapshots (`25 / 50 / 75 / 100%`) | `313, 625, 938, 1250` | `310` (`b229fbf8…`), `620` (`db95d25a…`), `930` (`2e5364e5…`), `1240` (`85884a14…`) | `310` (`5e3ec912…`), `620` (`40a459f6…`), `930` (`9ca32f22…`), `1240` (`0ced39d8…`) |

Training throughput (`0.580 s/study`), peak VRAM (`10.46 GB`), loss convergence (`1.045` vs. `1.046`), and gradient clipping (`88.9%` vs. `88.1%`) are nearly identical across `B1-Clean`, `B1-RandomDrop`, and historical `B1-Raw`, confirming clean optimization parity across servers.

---

## 2. Task E — Primary Outcomes on Full Validation Population (`n = 1,131` Studies, `mimic_cxr_val_sheet.json` `ba794c35…`)

All four models were evaluated on the exact `1,131` label-bearing validation studies (`605` AP, `526` PA; `448` validation patients) with identical prompts, greedy decoding (`max_new_tokens = 256`, `eos = [1, 106]`, `bs = 4`), and CheXbert (`bs = 32`). **Primary comparison is strictly `B1-Clean` vs. `B1-RandomDrop`** (matched study count, projection split, optimizer steps, and schedule); comparisons to `B1-Raw` (`1,250` steps, `20,000` studies) and `B0` are secondary.

### 2.1 Four-Way Summary of Primary & Report-Generation Outcomes

| Metric (`n = 1,131`; `605` AP / `526` PA) | `B0` *(zero-shot)* | `B1-Raw` *(20k, 1,250 st)* | **`B1-Clean` *(19,842, 1,240 st)*** | **`B1-RandomDrop` *(19,842, 1,240 st)*** |
|---|---:|---:|---:|---:|
| **Primary 1: AP Header-Only Rate (`count / 605`)** | `0.00%` (`0`) | `15.87%` (`96`) | **`0.00%` (`0`)** | `8.26%` (`50`) |
| Overall Header-Only Rate (`count / 1,131`) | `0.00%` (`0`) | `8.49%` (`96`) | **`0.00%` (`0`)** | `4.42%` (`50`) |
| AP `"…is/are submitted"` Path Entry (`count / 605`) | `0.00%` (`0`) | `15.87%` (`96`) | **`0.00%` (`0`)** | `8.26%` (`50`) |
| AP Technical Header Opening Rate | `0.00%` | `19.83%` | **`2.48%`** | `13.22%` |
| **Primary 2: CheXbert 5-Main Macro F1 (Overall)** | `0.3448` | `0.2495` | **`0.3119`** | `0.2850` |
| CheXbert 5-Main Micro F1 (Overall) | `0.5394` | `0.4244` | **`0.5127`** | `0.4679` |
| CheXbert 5-Main Micro Precision / Recall | `0.5006 / 0.5847` | `0.6117 / 0.3249` | **`0.6074 / 0.4435`** | `0.5948 / 0.3856` |
| CheXbert 5-Main Macro / Micro F1 — **AP (`n = 605`)** | `0.3485 / 0.5385` | `0.2297 / 0.3924` | **`0.2920 / 0.4989`** | `0.2581 / 0.4489` |
| CheXbert 5-Main Macro / Micro F1 — **PA (`n = 526`)** | `0.3228 / 0.5421` | `0.3133 / 0.5084` | **`0.3551 / 0.5524`** | `0.3551 / 0.5190` |
| CheXbert 14-All Macro / Micro F1 | `0.3160 / 0.5315` | `0.2428 / 0.4301` | **`0.2853 / 0.5112`** | `0.2620 / 0.4646` |
| CheXbert 14-All Micro Precision / Recall | `0.5215 / 0.5420` | `0.4987 / 0.3780` | **`0.5568 / 0.4724`** | `0.5233 / 0.4178` |
| Report Length (`mean` / `median` / `p05` / `≤10w`%) | `57.0 / 44 / 33 / 0.0%` | `27.9 / 21 / 10 / 8.6%` | **`33.5 / 28 / 15 / 0.0%`** | `32.1 / 27 / 15 / 4.4%` |
| Unique Exact Reports / Top-3 Exact Share | `750` / `21.49%` | `555` / `36.25%` | **`669` / `33.95%`** | `630` / `35.28%` |
| Jaccard-0.80 Clusters / Top-3 Cluster Share | `585` / `34.04%` | `459` / `42.35%` | **`559` / `37.40%`** | `510` / `38.90%` |
| Teacher-Forced Validation Report Loss (`mean`) | `2.7381` | `1.0191` | `1.0359` | `1.0199` |

### 2.2 Paired Patient-Clustered 95% Bootstrap Contrasts (`B = 2,000`, `seed = 2026`)

| Outcome | **Primary: `B1-Clean − B1-RandomDrop`** | Secondary: `B1-Clean − B1-Raw` | Secondary: `B1-Clean − B0` |
|---|---|---|---|
| **AP Header-Only Rate** | **`−8.26 pp` (`[−12.34, −4.62 pp]`)** | **`−15.87 pp` (`[−20.00, −11.72 pp]`)** | `0.00 pp` (`[0.00, 0.00]`) |
| **5-Main Macro F1 (Overall)** | **`+0.0269` (`[−0.0000, +0.0531]`)** | **`+0.0624` (`[+0.0298, +0.1026]`)** | `−0.0329` (`[−0.0690, +0.0081]`) |
| **5-Main Micro F1 (Overall)** | **`+0.0448` (`[+0.0153, +0.0743]`)** | **`+0.0883` (`[+0.0544, +0.1207]`)** | `−0.0268` (`[−0.0658, +0.0101]`) |
| **5-Main Macro F1 — AP (`n = 605`)** | **`+0.0340` (`[+0.0012, +0.0653]`)** | **`+0.0623` (`[+0.0343, +0.0905]`)** | `−0.0565` (`[−0.0904, −0.0232]`) |
| **5-Main Micro F1 — AP (`n = 605`)** | **`+0.0500` (`[+0.0138, +0.0881]`)** | **`+0.1065` (`[+0.0660, +0.1486]`)** | `−0.0396` (`[−0.0879, +0.0023]`) |
| 5-Main Macro / Micro F1 — PA (`n = 526`) | `0.0000` (`[−0.049, +0.034]`) / `+0.0334` | `+0.0418` / **`+0.0440` (`[+0.001, +0.086]`)** | `+0.0323` / `+0.0103` *(Clean > B0)* |
| **14-All Macro / Micro F1** | **`+0.0233` (`[+0.006, +0.041]`)** / **`+0.0465` (`[+0.025, +0.067]`)** | **`+0.0425`** / **`+0.0811`** | `−0.0306` / `−0.0204` |

**Per-observation CheXbert F1 highlights (`B0` → `B1-Raw` → `B1-RandomDrop` → `B1-Clean`):** `cardiomegaly` `0.529 → 0.459 → 0.498 →` **`0.523`**; `pleural_effusion` `0.681 → 0.538 → 0.611 →` **`0.678`**; `edema` `0.465 → 0.250 → 0.245 →` **`0.288`**; `consolidation` `0.000 → 0.000 → 0.071 →` **`0.071`**; `atelectasis` `0.425 → 0.284 → 0.327 →` **`0.399`**; `support_devices` `0.787 → 0.702 → 0.717 →` **`0.799`**; `no_finding` `0.580 → 0.501 → 0.548 →` **`0.583`**.

---

## 3. Canonical AP/PA Post-Header `<end_of_turn>` (ID `106`) Probe (`n = 60` Stratified Studies)

Evaluated all four models on `10.20.49.124` Card 0 (`eval_task_e_eot_probe_gpu.py`, `214.4 s = 0.0596` GPU-h, peak `8.34 GB`, exit `0`):

| Model | AP `"Portable AP upright chest radiograph ___ at ___ is submitted."`: `top1=106` / `mean P(106)` / `margin (nats)` | PA `"PA and lateral views of the chest provided."`: `top1=106` / `mean P(106)` / `margin (nats)` |
|---|---|---|
| `B0` | `0.0%` / `0.00000` / `−13.68 ± 0.36` | `0.0%` / `0.00000` / `−13.45 ± 0.42` |
| `B1-Raw` | **`100.0%`** / **`0.98494`** / **`+4.61 ± 0.51`** | `0.0%` / `0.00353` / `−5.77 ± 1.25` |
| **`B1-Clean`** | **`0.0%`** / **`0.00106`** / **`−6.43 ± 0.76`** | **`0.0%`** / **`0.00073`** / **`−6.96 ± 0.98`** |
| **`B1-RandomDrop`** | **`100.0%`** / **`0.98484`** / **`+4.74 ± 0.22`** | `0.0%` / `0.00532` / `−5.01 ± 1.13` |

**Causal Mechanism Proof (H7):** Removing the 158 confirmed incomplete targets shifts `logit(<end_of_turn>) − max_non_eos` immediately after the canonical AP trap header by **`−11.17` nats** (`+4.74 → −6.43`), collapsing `P(106)` from **`0.9848` (`100%` stop)** in `B1-RandomDrop` to **`0.0011` (`0%` stop)** in `B1-Clean`.

---

## 4. Direct Fact QA, Visual Discrimination, Matched-Pair Ranking & Affine Logit Compression

### 4.1 Direct Fact QA, Visual Contribution & Matched-Pair Ranking (`n = 2,519` Qs; `323` Matched Pairs)

| Metric | `B0` | `B1-Raw` | **`B1-Clean`** | `B1-RandomDrop` | `B1-Clean − B1-RandomDrop` (Dependence-Aware 95% CI) |
|---|---:|---:|---:|---:|---|
| `correct_image` Acc / Balanced Acc | `0.7404 / 0.8583` | `0.7428 / 0.8550` | **`0.7491 / 0.8304`** | `0.7050 / 0.8395` | `+4.41 pp` acc / `−0.91 pp` bal. acc |
| `no_image` Acc / Balanced Acc | `0.4514 / 0.6904` | `0.5641 / 0.7298` | `0.5756 / 0.7348` | `0.5641 / 0.7298` | `+1.15 pp` / `+0.50 pp` |
| `neutral_image` / `random_image` Acc | `0.5189 / 0.5264` | `0.5756 / 0.5474` | `0.5756 / 0.5518` | `0.5756 / 0.4784` | `0.00 pp` / `+7.35 pp` |
| `V_raw` (`correct − no_image`, YES/NO, nats) | `+1.091` (`+1.50 / −0.52`) | `−0.028` (`+0.11 / −0.56`) | `−0.363` (`−0.22 / −0.94`) | `−0.209` (`−0.17 / −0.37`) | Driven by SFT prior shift + logit compression |
| **Pooled Mean Per-Observation AUROC (10 obs)** | `0.7964` | `0.7879` | **`0.7929`** | `0.7953` | Visual discrimination preserved |
| **Matched-Pair Pairwise Rank Acc (`323` pairs)** | `0.8204` (`[0.778, 0.863]`) | `0.8359` (`[0.796, 0.875]`) | **`0.8421`** (dyad `[0.800, 0.884]`, jk `[0.783, 0.901]`, pig `[0.764, 0.904]`) | `0.8266` (`[0.786, 0.868]`) | **`+0.0155`** (dyad `[−0.010, +0.041]`, pig `[−0.026, +0.064]`) |
| Matched-Pair `S_prob` (`323` pairs) | `0.4273` (`[0.363, 0.492]`) | `0.2856` (`[0.253, 0.318]`) | `0.2758` (`[0.244, 0.307]`) | `0.2795` (`[0.248, 0.311]`) | `−0.0038` (dyad `[−0.017, +0.010]`) |
| Matched-Pair `D_logodds` (nats) | `6.5509` (`[5.76, 7.34]`) | `1.5878` (`[1.41, 1.77]`) | `1.4888` (`[1.32, 1.66]`) | `1.5848` (`[1.40, 1.77]`) | `−0.0960` (dyad `[−0.151, −0.041]`) |
| Matched-Opp Non-Target Disturbance `\|Δp\|` (`604`) | `0.1893` | `0.1645` | **`0.1468`** | `0.1657` | Lowest non-target disturbance |
| Cross-Fitted Affine vs. `B0`: `R²_oof` / `median a_k` | Ref (`1.000`) | `0.8868` / `0.2063` | **`0.8836` / `0.1973`** | `0.9102` / `0.2011` | ~`5×` logit compression unchanged by cleaning |

### 4.2 Per-Observation AUROC Breakdown (`n = 10` Eligible Observations)

| Observation | `B0` | `B1-Raw` | **`B1-Clean`** | `B1-RandomDrop` | `B1-Clean − B1-RandomDrop` (`95% CI`) | `B1-Clean − B0` (`95% CI`) |
|---|---:|---:|---:|---:|---|---|
| `pleural_effusion` | `0.9383` | `0.9304` | `0.9317` | `0.9338` | `−0.0021` (`[−0.011, +0.005]`) | `−0.0067` (`[−0.019, +0.006]`) |
| `consolidation` | `0.9362` | `0.9349` | `0.9235` | `0.9345` | `−0.0111` (`[−0.029, +0.004]`) | `−0.0128` (`[−0.046, +0.016]`) |
| `edema` | `0.8874` | `0.8867` | **`0.8944`** | `0.8899` | `+0.0045` (`[−0.007, +0.016]`) | `+0.0070` (`[−0.018, +0.035]`) |
| `lung_opacity` | `0.8641` | `0.8212` | `0.8383` | `0.8408` | `−0.0025` (`[−0.031, +0.026]`) | `−0.0258` (`[−0.076, +0.027]`) |
| `cardiomegaly` | `0.8241` | `0.8326` | **`0.8597`** | `0.8366` | **`+0.0231` (`[+0.005, +0.043]`)** | `+0.0356` (`[−0.001, +0.075]`) |
| `enlarged_cardiomediastinum` | `0.8229` | `0.7951` | **`0.8455`** | `0.8247` | `+0.0208` (`[−0.048, +0.103]`) | `+0.0226` (`[−0.095, +0.120]`) |
| `pneumonia` | `0.7720` | `0.7523` | `0.7545` | `0.7591` | `−0.0046` (`[−0.022, +0.013]`) | `−0.0175` (`[−0.061, +0.022]`) |
| **`pneumothorax`** | `0.7297` | `0.6416` | **`0.6495`** | `0.6385` | `+0.0110` (`[−0.016, +0.040]`) | **`−0.0802` (`[−0.166, −0.007]`)** |
| `support_devices` | `0.6730` | `0.5762` | `0.6070` | `0.5948` | `+0.0122` (`[−0.018, +0.059]`) | `−0.0660` (`[−0.207, +0.113]`) |
| `fracture` *(low support)* | `0.5167` | `0.7083` | `0.6250` | `0.7000` | `−0.0750` (`[−0.250, 0.000]`) | `+0.1083` (`[−0.182, +0.500]`) |

Notably, `B1-Clean` significantly lifts `cardiomegaly` AUROC (`+0.023` over `B1-RandomDrop`, `+0.027` over `B1-Raw`), whereas the selective `pneumothorax` AUROC drop vs. `B0` (`−0.080`, CI `[−0.166, −0.007]`) persists across all three SFT arms, showing it is an intrinsic effect of report SFT rather than the 158 header-only targets.

---

## 5. Independent 2×2 Image × Context & Conflict-Prefix Robustness (`B0` vs. `B1-Raw` vs. `B1-Clean` vs. `B1-RandomDrop`)

Evaluated `B1-Clean` and `B1-RandomDrop` on the exact same strictly patient-disjoint 2×2 panel (`7882b569…`, `52` pairs / `74` pair patients; `diag_pp_d2_2x2_context_gpu.py --ckpts b1clean,b1rdrop`, `10.20.49.124` Card 1, `942.0 s = 0.2617` GPU-h, peak `8.65 GB`, exit `0`):

| 2×2 Context Robustness Metric (`7882b569…`) | `B0` *(Task C2, `122`)* | `B1-Raw` *(Task C2, `122`)* | **`B1-Clean` *(Task E, `124`)*** | **`B1-RandomDrop` *(Task E, `124`)*** | Paired `RDrop − Clean` (Dyadic / Pigeonhole 95% CI) |
|---|---:|---:|---:|---:|---|
| 2×2 Main Effect of Image (`LO`, nats) | `+0.956` | `+0.362` | **`+0.374`** | `+0.375` | `+0.001` (`[−0.053, +0.055]` / `[−0.090, +0.085]`) |
| 2×2 Main Effect of Text (`LO`, nats) | `+13.273` | `+2.802` | **`+2.816`** | `+2.849` | `+0.033` (`[−0.047, +0.112]` / `[−0.094, +0.150]`) |
| Image-to-Text Ratio `\|Δ_img\| / \|Δ_txt\|` | `0.072` | `0.129` | **`0.133`** | `0.132` | Identical (`~7.5×` text dominance) |
| Interaction `Img × Txt` (`LO`, nats) | `+0.790` | `−0.411` | **`−0.401`** | `−0.356` | `+0.046` (`[−0.027, +0.118]`) |
| **Conflict Follows Image (`104` trials)** | `8.65%` | `10.58%` | **`13.46%`** (`[6.3, 20.6%]`) | `9.62%` (`[3.1, 16.2%]`) | `−3.85 pp` (`[−8.4, +0.7]` / `[−12.3, +2.6]`) |
| **Conflict Follows Text (`104` trials)** | **`91.35%`** | **`89.42%`** | **`86.54%`** | **`90.38%`** | **Severe textual override persists** |
| Pairwise Visual Rank Acc (`C0 / Ctx+ / Ctx-`) | `0.750 / 0.731 / 0.538` | `0.808 / 0.538 / 0.760` | **`0.789 / 0.654 / 0.712`** | `0.817 / 0.654 / 0.750` | All 3 CIs span zero |
| Cont-Only Recovery on `I+_C-` *(conflict, `n=24`)* | `4.17%` (`1/24`) | `0.00%` (`0/24`) | **`0.00%` (`0/24`)** | `0.00%` (`0/24`) | Zero recovery under conflicting negative prefix |
| Full-Text False Positive on `I-_C+` *(conflict, `n=24`)* | `95.83%` | `95.83%` | **`100.00%` (`24/24`)** | `95.83%` (`23/24`) | Zero self-correction of false-positive prefix |
| Natural Erroneous Prefix (`n = 30`): Cont Recovery | `11.11%` (`3/27`) | `6.67%` (`2/30`) | **`0.00%` (`0/30`)** | `0.00%` (`0/30`) | Zero recovery after false-normal opening |

**Key Takeaway:** Targeted supervision cleaning (`B1-Clean`) completely disarms the AP premature-termination trap and delivers clean, statistically grounded CheXbert report-agreement gains over `B1-RandomDrop`, **yet leaves textual-context override (`86.5%` text-following in conflict Fact QA, `0%` recovery on conflicting and self-erroneous continuations), logit compression (`a ≈ 0.20`), and stock-report concentration (`34.0%` top-3) intact**.
